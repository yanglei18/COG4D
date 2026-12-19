"""Executable end-to-end COG4D framework with strict provenance closure."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import cast

from cog4d.backends import create_backend, managed_backend
from cog4d.backends.base import (
    DenseMatcherBackend,
    ObjectCompletionBackend,
    ObjectPoseInitializerBackend,
)
from cog4d.composition import (
    compose_full_scene,
    export_composed_pointclouds,
)
from cog4d.config import config_hash
from cog4d.contracts import (
    FULL_RUN_SCHEMA_VERSION,
    LAYERED_FULL_RUN_SCHEMA_VERSION,
    FullRunManifest,
    FullSceneManifest,
    GroundingArtifactRecord,
    HypothesisArtifactRecord,
    ObjectQueries,
    SceneExportRecord,
    SequenceManifest,
    correspondence_manifest_payload,
    full_run_complete_payload,
    grounding_manifest_payload,
    json_sha256,
    scene_exports_manifest_payload,
)
from cog4d.full_config import (
    FullCog4DConfig,
    correspondence_config_hash,
)
from cog4d.io import file_artifact, json_contract_artifact
from cog4d.io.artifacts import atomic_write_json, load_json, sha256_file
from cog4d.pipeline.correspondence_stage import (
    CorrespondenceStageResult,
    run_correspondence_stage,
)
from cog4d.pipeline.grounding_stage import (
    GroundingStageResult,
    run_grounding_stage,
)
from cog4d.pipeline.pose_initialization_stage import (
    PoseInitializationStageResult,
    run_pose_initialization_stage,
)
from cog4d.pipeline.v1 import V1RunResult, backend_mapping, run_v1
from cog4d.runtime.full_verify import verify_full_run
from cog4d.runtime.inputs import normalize_sequence_inputs
from cog4d.runtime.verify import VerificationReport


@dataclass(frozen=True, slots=True)
class FullRunResult:
    output_root: Path
    foundation: V1RunResult
    pose_initialization: PoseInitializationStageResult | None
    correspondences: CorrespondenceStageResult
    grounding: GroundingStageResult
    scene: FullSceneManifest
    full_run_manifest: FullRunManifest
    verification: VerificationReport


def _match(
    sequence: SequenceManifest,
    foundation: V1RunResult,
    config: FullCog4DConfig,
    root: Path,
    pose_initialization: PoseInitializationStageResult | None,
) -> CorrespondenceStageResult:
    correspondence_hash = correspondence_config_hash(config)
    with managed_backend(
        cast(
            DenseMatcherBackend,
            create_backend(
                "matching",
                config.matching.name,
                backend_mapping(
                    config.matching,
                    correspondence_hash,
                    option_overrides={"artifact_root": str(root)},
                ),
            ),
        )
    ) as matcher:
        correspondences = run_correspondence_stage(
            sequence=sequence,
            geometry=foundation.geometry,
            tracks=foundation.tracks,
            track_manifest=foundation.decomposition.track_manifest,
            completion=foundation.completion,
            pose_initialization=(
                None
                if pose_initialization is None
                else pose_initialization.manifest
            ),
            matcher=matcher,
            config=config,
            output_root=root,
        )
    return correspondences


def run_full(
    *,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    config: FullCog4DConfig,
    output_root: Path | None = None,
    input_base_dir: Path | None = None,
    foundation_result: V1RunResult | None = None,
) -> FullRunResult:
    """Run decomposition, completion, correspondence grounding, and composition."""

    sequence = normalize_sequence_inputs(sequence, base_dir=input_base_dir)
    queries.validate_against(sequence)
    root = (output_root or Path(config.foundation.pipeline.output_root)).resolve()
    if config.grounding.refines_scene and (
        foundation_result is not None
        or config.pose_initialization.source == "sam3d_stage1_per_observation"
        or (root / "run_manifest.json").exists()
    ):
        raise ValueError("scene refinement needs a fresh run with canonical placement")
    root.mkdir(parents=True, exist_ok=True)
    (root / "full_run_complete.json").unlink(missing_ok=True)
    if not (
        config.composition.retain_observed_environment
        and config.composition.retain_complete_objects
    ):
        raise ValueError(
            "object-complete scene output requires environment and object retention"
        )

    run_started = perf_counter()
    pose_initialization: PoseInitializationStageResult | None = None
    pose_initialization_duration = 0.0
    use_stage1_pose = (
        config.pose_initialization.source == "sam3d_stage1_per_observation"
    )
    if foundation_result is None and use_stage1_pose:
        completion_resource = cast(
            ObjectCompletionBackend,
            create_backend(
                "completion",
                config.foundation.completion.name,
                backend_mapping(
                    config.foundation.completion,
                    config_hash(config.foundation),
                    option_overrides={"artifact_root": str(root)},
                ),
            ),
        )
        if not isinstance(completion_resource, ObjectPoseInitializerBackend):
            raise TypeError(
                "configured completion backend does not support pose initialization"
            )
        foundation_started = perf_counter()
        with managed_backend(completion_resource) as shared_backend:
            foundation = run_v1(
                sequence=sequence,
                queries=queries,
                config=config.foundation,
                output_root=root,
                completion_backend=shared_backend,
            )
            foundation_duration = perf_counter() - foundation_started
            pose_started = perf_counter()
            pose_initialization = run_pose_initialization_stage(
                sequence=sequence,
                geometry=foundation.geometry,
                tracks=foundation.tracks,
                track_manifest=foundation.decomposition.track_manifest,
                completion=foundation.completion,
                decomposition_manifest=foundation.decomposition.manifest,
                pose_candidates=foundation.decomposition.pose_candidates,
                backend=cast(ObjectPoseInitializerBackend, shared_backend),
                config=config,
                output_root=root,
            )
            pose_initialization_duration = perf_counter() - pose_started
    elif foundation_result is None:
        foundation_started = perf_counter()
        foundation = run_v1(
            sequence=sequence,
            queries=queries,
            config=config.foundation,
            output_root=root,
        )
        foundation_duration = perf_counter() - foundation_started
    else:
        foundation = foundation_result
        foundation_duration = 0.0
        _validate_foundation_result(
            foundation=foundation,
            sequence=sequence,
            queries=queries,
            root=root,
        )
        if (
            config.foundation.pipeline.background_fusion is not None
            and foundation.run_manifest.config_hash != config_hash(config.foundation)
        ):
            raise ValueError("Background fusion requires a matching fused foundation")
        if (
            (
                config.foundation.pipeline.retry_failed_matching
                or config.foundation.pipeline.coherent_depth_retry
            )
            and foundation.run_manifest.config_hash != config_hash(config.foundation)
        ):
            raise ValueError(
                "matching retries require the original retry-enabled foundation"
            )
        if use_stage1_pose:
            pose_started = perf_counter()
            pose_resource = cast(
                ObjectPoseInitializerBackend,
                create_backend(
                    "completion",
                    config.foundation.completion.name,
                    backend_mapping(
                        config.foundation.completion,
                        config_hash(config.foundation),
                        option_overrides={"artifact_root": str(root)},
                    ),
                ),
            )
            with managed_backend(pose_resource) as pose_backend:
                pose_initialization = run_pose_initialization_stage(
                    sequence=sequence,
                    geometry=foundation.geometry,
                    tracks=foundation.tracks,
                    track_manifest=foundation.decomposition.track_manifest,
                    completion=foundation.completion,
                    decomposition_manifest=foundation.decomposition.manifest,
                    pose_candidates=foundation.decomposition.pose_candidates,
                    backend=pose_backend,
                    config=config,
                    output_root=root,
                )
            pose_initialization_duration = perf_counter() - pose_started
    correspondence_hash = correspondence_config_hash(config)
    correspondence_started = perf_counter()
    correspondences = _match(sequence, foundation, config, root, pose_initialization)
    scene_shapes = None
    if config.grounding.refines_scene:
        from cog4d.pipeline.scene_shapes import prepare_scene_shapes
        from cog4d.pipeline.v1 import commit_matching_shapes

        selected, scene_shapes = prepare_scene_shapes(root, config, correspondences)
        if selected != foundation.completion:
            foundation = commit_matching_shapes(foundation, selected)
            # A changed canonical surface invalidates its rendered pixel indices.
            (root / "correspondences").rename(root / "initial_correspondences")
            for filename in ("correspondence_timings.json", "matching_retries.json"):
                old = root / "diagnostics" / filename
                if old.exists():
                    old.rename(old.with_name("initial_" + filename))
            correspondences = _match(sequence, foundation, config, root, None)
    correspondence_duration = perf_counter() - correspondence_started
    grounding_started = perf_counter()
    grounding = run_grounding_stage(
        track_manifest=foundation.decomposition.track_manifest,
        completion=foundation.completion,
        correspondences=correspondences,
        scene_coordinate=foundation.geometry.frames[0].coordinate,
        geometry=foundation.decomposition.geometry_manifest,
        config=config,
        output_root=root,
        completion_config_hash=foundation.run_manifest.config_hash,
        scene_shapes=scene_shapes,
    )
    grounding_duration = perf_counter() - grounding_started
    composition_started = perf_counter()
    grounding_hash = config_hash(config.grounding)
    composition_hash = config_hash(config.composition)
    scene = compose_full_scene(
        sequence_id=sequence.sequence_id,
        frames=sequence.frames,
        coordinate=foundation.geometry.frames[0].coordinate,
        observed_environment=(
            foundation.decomposition.manifest.unowned_observed_environment
        ),
        tracks=grounding.tracks,
        sequence_manifest_sha256=json_sha256(sequence),
        decomposition_manifest_sha256=json_sha256(foundation.decomposition.manifest),
        completion_manifest_sha256=json_sha256(foundation.completion),
        completion_config_hash=foundation.run_manifest.config_hash,
        grounding_config_hash=grounding_hash,
        interpolate_missing_poses=config.composition.interpolate_missing_poses,
    )
    full_manifest = _persist_terminal_graph(
        root=root,
        config=config,
        foundation=foundation,
        correspondences=correspondences,
        grounding=grounding,
        pose_initialization=pose_initialization,
        scene=scene,
        correspondence_hash=correspondence_hash,
        grounding_hash=grounding_hash,
        composition_hash=composition_hash,
    )
    preliminary = verify_full_run(
        root,
        require_complete=False,
        verified_foundation=foundation.verification,
    )
    if not preliminary.ok:
        raise RuntimeError(
            "Full-run artifact verification failed: " + "; ".join(preliminary.errors)
        )
    full_path = root / "full_run_manifest.json"
    complete_path = root / "full_run_complete.json"
    complete_payload = full_run_complete_payload(
        manifest=full_manifest,
        full_run_manifest_sha256=sha256_file(full_path),
        scene_frame_count=len(scene.frames),
    )
    atomic_write_json(complete_path, complete_payload)
    if load_json(complete_path) != complete_payload:
        raise RuntimeError("Terminal full-run marker differs after atomic commit")
    marker_warning = "terminal full-run marker not written yet"
    verification = VerificationReport(
        status=preliminary.status,
        checked_artifacts=preliminary.checked_artifacts + 1,
        errors=preliminary.errors,
        warnings=tuple(
            warning for warning in preliminary.warnings if warning != marker_warning
        ),
    )
    if not verification.ok:
        raise RuntimeError(
            "Terminal full-run verification failed: " + "; ".join(verification.errors)
        )
    composition_duration = perf_counter() - composition_started
    atomic_write_json(
        root / "diagnostics/full_timings.json",
        {
            "schema_version": "cog4d_full_timings_v1",
            "foundation_seconds": foundation_duration,
            "pose_initialization_seconds": pose_initialization_duration,
            "correspondence_seconds": correspondence_duration,
            "grounding_seconds": grounding_duration,
            "composition_persistence_and_verification_seconds": (
                composition_duration
            ),
            "total_seconds": perf_counter() - run_started,
        },
    )
    return FullRunResult(
        output_root=root,
        foundation=foundation,
        pose_initialization=pose_initialization,
        correspondences=correspondences,
        grounding=grounding,
        scene=scene,
        full_run_manifest=full_manifest,
        verification=verification,
    )


def _validate_foundation_result(
    *,
    foundation: V1RunResult,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    root: Path,
) -> None:
    if foundation.output_root.resolve() != root:
        raise ValueError("persisted foundation and full run must share one root")
    if not foundation.verification.ok:
        raise ValueError("persisted foundation must pass artifact verification")
    if foundation.run_manifest.sequence_id != sequence.sequence_id:
        raise ValueError("persisted foundation targets a different sequence")
    if foundation.run_manifest.input_manifest_sha256 != json_sha256(sequence):
        raise ValueError("persisted foundation sequence hash does not match")
    if foundation.run_manifest.object_queries_sha256 != json_sha256(queries):
        raise ValueError("persisted foundation query hash does not match")


def _persist_terminal_graph(
    *,
    root: Path,
    config: FullCog4DConfig,
    foundation: V1RunResult,
    correspondences: CorrespondenceStageResult,
    grounding: GroundingStageResult,
    pose_initialization: PoseInitializationStageResult | None,
    scene: FullSceneManifest,
    correspondence_hash: str,
    grounding_hash: str,
    composition_hash: str,
) -> FullRunManifest:
    hypothesis_records = tuple(
        HypothesisArtifactRecord(
            sequence_id=item.hypothesis.sequence_id,
            track_id=item.track_id,
            track_uid=item.hypothesis.track_uid,
            frame_id=item.hypothesis.frame_id,
            frame_index=item.hypothesis.frame_index,
            candidate_index=item.hypothesis.candidate_index,
            pair_match_payload=item.payload_artifact,
            correspondence_hypothesis=item.hypothesis_artifact,
            rendering_point_index=item.point_index_artifact,
            pair_match_payload_sha256=json_sha256(item.payload),
            hypothesis_sha256=json_sha256(item.hypothesis),
            observation_source_pixels=item.observation_pixels_artifact,
            rendering_pixels=item.rendering_pixels_artifact,
            pose_cue_sha256=item.pose_cue_sha256,
        )
        for item in correspondences.artifacts
    )
    correspondence_ref = json_contract_artifact(
        root,
        "correspondence_manifest.json",
        correspondence_manifest_payload(
            sequence_id=foundation.run_manifest.sequence_id,
            config_hash=correspondence_hash,
            hypotheses=hypothesis_records,
        ),
    )
    grounding_records = tuple(
        GroundingArtifactRecord(
            sequence_id=item.grounded_track.sequence_id,
            track_id=item.track_id,
            track_uid=item.grounded_track.track_uid,
            grounded_track=item.artifact,
            grounded_track_sha256=json_sha256(item.grounded_track),
            selected_hypothesis_sha256s=tuple(
                observation.hypothesis_sha256
                for observation in item.grounded_track.trajectory.observations
            ),
        )
        for item in grounding.artifacts
    )
    grounding_ref = json_contract_artifact(
        root,
        "grounding_manifest.json",
        grounding_manifest_payload(
            sequence_id=foundation.run_manifest.sequence_id,
            config_hash=grounding_hash,
            records=grounding_records,
            outcomes=grounding.outcomes,
            grounding_config=asdict(config.grounding),
        ),
    )
    scene_ref = json_contract_artifact(root, "full_scene.json", scene)
    scene_exports: tuple[SceneExportRecord, ...] = ()
    scene_exports_ref = None
    if config.composition.materialize_scene_frames:
        scene_exports = export_composed_pointclouds(
            manifest=scene,
            run_root=root,
        )
        scene_exports_ref = json_contract_artifact(
            root,
            "scene_exports.json",
            scene_exports_manifest_payload(
                sequence_id=foundation.run_manifest.sequence_id,
                config_hash=composition_hash,
                records=scene_exports,
            ),
        )
    foundation_ref = file_artifact(
        root,
        root / "run_manifest.json",
        media_type="application/json",
    )
    full_run = FullRunManifest(
        sequence_id=foundation.run_manifest.sequence_id,
        foundation_run_manifest=foundation_ref,
        correspondence_manifest=correspondence_ref,
        grounding_manifest=grounding_ref,
        full_scene_manifest=scene_ref,
        scene_exports_manifest=scene_exports_ref,
        hypotheses=hypothesis_records,
        grounding=grounding_records,
        scene_exports=scene_exports,
        foundation_config_hash=foundation.run_manifest.config_hash,
        correspondence_config_hash=correspondence_hash,
        grounding_config_hash=grounding_hash,
        composition_config_hash=composition_hash,
        pose_initialization_manifest=(
            None if pose_initialization is None else pose_initialization.artifact
        ),
        schema_version=(
            LAYERED_FULL_RUN_SCHEMA_VERSION
            if pose_initialization is None
            else FULL_RUN_SCHEMA_VERSION
        ),
    )
    json_contract_artifact(root, "full_run_manifest.json", full_run)
    return full_run
