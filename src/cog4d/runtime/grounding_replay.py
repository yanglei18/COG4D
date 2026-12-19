"""Recompute grounding and scene composition from persisted correspondences."""

from __future__ import annotations

import errno
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from cog4d.composition import compose_full_scene, export_composed_pointclouds
from cog4d.config import config_hash
from cog4d.contracts import (
    CompletionManifest,
    CorrespondenceHypothesis,
    FullRunManifest,
    FullSceneManifest,
    GroundedTrack,
    GroundingArtifactRecord,
    HypothesisArtifactRecord,
    PairMatchRequest,
    RunManifest,
    SceneExportRecord,
    SequenceManifest,
    TrackManifest,
    full_run_complete_payload,
    grounding_manifest_payload,
    json_sha256,
    scene_exports_manifest_payload,
)
from cog4d.full_config import FullCog4DConfig, correspondence_config_hash
from cog4d.grounding import HypothesisData
from cog4d.grounding.diagnostics import track_diagnostics
from cog4d.io import file_artifact, json_contract_artifact
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.pipeline.correspondence_stage import CorrespondenceStageResult
from cog4d.pipeline.grounding_stage import GroundingStageResult, run_grounding_stage
from cog4d.runtime.full_verify import verify_full_run
from cog4d.runtime.verify import VerificationReport
from cog4d.visualization.artifacts import ArtifactLoader, load_visualization_source


@dataclass(frozen=True, slots=True)
class GroundingReplayResult:
    """Verified outputs from one correspondence-preserving grounding replay."""

    output_root: Path
    grounding: GroundingStageResult
    scene: FullSceneManifest
    verification: VerificationReport
    diagnostics_path: Path


def replay_grounding(
    *,
    source_root: Path,
    output_root: Path,
    config: FullCog4DConfig,
) -> GroundingReplayResult:
    """Clone a completed run and recompute only grounding and composition."""

    source = source_root.expanduser().resolve()
    output = output_root.expanduser().resolve()
    _validate_roots(source, output)
    source_view = load_visualization_source(source, stage="correspondence")
    completion = _load_completion(source_view.loader, source_view.run_manifest)
    previous_full = FullRunManifest.read_json(source / "full_run_manifest.json")
    _validate_replay_config(previous_full, config)
    previous_tracks = _load_grounded_tracks(source_view.loader, previous_full)
    hypotheses = _load_hypotheses(
        loader=source_view.loader,
        records=source_view.hypotheses,
        sequence=source_view.sequence,
        tracks=source_view.tracks,
        include_render_request=config.grounding.uses_completion_seed,
    )

    _clone_run(source, output)
    (output / "full_run_complete.json").unlink(missing_ok=True)
    correspondence_result = CorrespondenceStageResult(
        hypotheses_by_track=hypotheses,
        artifacts=(),
    )
    grounding = run_grounding_stage(
        track_manifest=source_view.tracks,
        completion=completion,
        correspondences=correspondence_result,
        scene_coordinate=source_view.geometry.frames[0].coordinate,
        geometry=source_view.geometry,
        config=config,
        output_root=output,
        completion_config_hash=previous_full.foundation_config_hash,
    )
    grounding_hash = config_hash(config.grounding)
    composition_hash = config_hash(config.composition)
    scene = compose_full_scene(
        sequence_id=source_view.sequence.sequence_id,
        frames=source_view.sequence.frames,
        coordinate=source_view.geometry.frames[0].coordinate,
        observed_environment=source_view.decomposition.unowned_observed_environment,
        tracks=grounding.tracks,
        sequence_manifest_sha256=json_sha256(source_view.sequence),
        decomposition_manifest_sha256=json_sha256(source_view.decomposition),
        completion_manifest_sha256=json_sha256(completion),
        completion_config_hash=previous_full.foundation_config_hash,
        grounding_config_hash=grounding_hash,
        interpolate_missing_poses=config.composition.interpolate_missing_poses,
    )
    full = _persist_replay_graph(
        root=output,
        previous=previous_full,
        config=config,
        grounding=grounding,
        scene=scene,
        grounding_hash=grounding_hash,
        composition_hash=composition_hash,
    )
    preliminary = verify_full_run(output, require_complete=False)
    if not preliminary.ok:
        raise RuntimeError(
            "Grounding replay verification failed: " + "; ".join(preliminary.errors)
        )
    atomic_write_json(
        output / "full_run_complete.json",
        full_run_complete_payload(
            manifest=full,
            full_run_manifest_sha256=sha256_file(output / "full_run_manifest.json"),
            scene_frame_count=len(scene.frames),
        ),
    )
    verification = verify_full_run(output, require_complete=True)
    if not verification.ok:
        raise RuntimeError(
            "Grounding replay terminal verification failed: "
            + "; ".join(verification.errors)
        )
    diagnostics_path = output / "diagnostics/grounding_replay.json"
    atomic_write_json(
        diagnostics_path,
        {
            "schema_version": "cog4d_grounding_replay_diagnostics_v1",
            "source_root": str(source),
            "selection_algorithm": config.grounding.selection_algorithm,
            "grounding_config_hash": grounding_hash,
            "before": track_diagnostics(previous_tracks),
            "after": track_diagnostics(grounding.tracks),
        },
    )
    return GroundingReplayResult(
        output_root=output,
        grounding=grounding,
        scene=scene,
        verification=verification,
        diagnostics_path=diagnostics_path,
    )


def _validate_roots(source: Path, output: Path) -> None:
    if not source.is_dir():
        raise ValueError(f"source run is not a directory: {source}")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("source and replay roots must be separate, non-nested paths")
    if output.exists():
        raise FileExistsError(f"replay output already exists: {output}")


def _validate_replay_config(
    previous: FullRunManifest,
    config: FullCog4DConfig,
) -> None:
    if correspondence_config_hash(config) != previous.correspondence_config_hash:
        raise ValueError("replay config changes the persisted correspondence stage")
    if (
        config.foundation.pipeline.background_fusion is not None
        and config_hash(config.foundation) != previous.foundation_config_hash
    ):
        raise ValueError("Background fusion requires a matching fused foundation")
    if not (
        config.composition.retain_observed_environment
        and config.composition.retain_complete_objects
    ):
        raise ValueError("replay must retain both environment and complete objects")


def _load_completion(
    loader: ArtifactLoader,
    run_manifest: RunManifest,
) -> CompletionManifest:
    artifact = run_manifest.completion_manifest
    if artifact is None:
        raise ValueError("source run has no completion manifest")
    return loader.contract(artifact, CompletionManifest)


def _load_grounded_tracks(
    loader: ArtifactLoader,
    full: FullRunManifest,
) -> tuple[GroundedTrack, ...]:
    return tuple(
        loader.contract(item.grounded_track, GroundedTrack) for item in full.grounding
    )


def _load_hypotheses(
    *,
    loader: ArtifactLoader,
    records: tuple[HypothesisArtifactRecord, ...],
    sequence: SequenceManifest,
    tracks: TrackManifest,
    include_render_request: bool = False,
) -> dict[int, tuple[HypothesisData, ...]]:
    frame_times = {
        frame.frame_index: (
            float(frame.timestamp)
            if frame.timestamp is not None
            else float(frame.frame_index)
        )
        for frame in sequence.frames
    }
    confidence = {
        (track.track_id, item.frame_index): (
            1.0 if item.score is None else max(float(item.score), 1e-12)
        )
        for track in tracks.tracks
        for item in track.observations
    }
    grouped: dict[int, list[HypothesisData]] = {}
    for record in records:
        hypothesis = loader.contract(
            record.correspondence_hypothesis,
            CorrespondenceHypothesis,
        )
        request = None
        if include_render_request:
            # ArtifactLoader checks file integrity. Bind the request to the
            # hypothesis too, without constructing thousands of PixelMatch objects.
            data = json.loads(loader.path(record.pair_match_payload).read_bytes())
            if (
                json_sha256(hypothesis) != record.hypothesis_sha256
                or hypothesis.pair_match_payload_sha256
                != record.pair_match_payload_sha256
                or json_sha256(data) != record.pair_match_payload_sha256
            ):
                raise ValueError("render request and hypothesis digests disagree")
            request = PairMatchRequest.from_dict(data["request"])
        grouped.setdefault(record.track_id, []).append(
            HypothesisData(
                sequence_id=hypothesis.sequence_id,
                track_uid=hypothesis.track_uid,
                frame_id=hypothesis.frame_id,
                frame_index=hypothesis.frame_index,
                candidate_index=hypothesis.candidate_index,
                canonical_points=np.asarray(
                    loader.array(hypothesis.canonical_points),
                    dtype=np.float64,
                ),
                scene_points=np.asarray(
                    loader.array(hypothesis.scene_points),
                    dtype=np.float64,
                ),
                weights=np.asarray(
                    loader.array(hypothesis.weights),
                    dtype=np.float64,
                ),
                hypothesis_sha256=record.hypothesis_sha256,
                render_request=request,
                timestamp_seconds=frame_times[hypothesis.frame_index],
                observation_confidence=confidence.get(
                    (record.track_id, hypothesis.frame_index),
                    1.0,
                ),
            )
        )
    return {
        track_id: tuple(
            sorted(
                values,
                key=lambda item: (item.frame_index, item.candidate_index),
            )
        )
        for track_id, values in grouped.items()
    }


def _link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in {errno.EXDEV, errno.EPERM, errno.ENOTSUP}:
            raise
        shutil.copy2(source, destination)
    return destination


def _clone_run(source: Path, output: Path) -> None:
    shutil.copytree(source, output, copy_function=_link_or_copy)


def _persist_replay_graph(
    *,
    root: Path,
    previous: FullRunManifest,
    config: FullCog4DConfig,
    grounding: GroundingStageResult,
    scene: FullSceneManifest,
    grounding_hash: str,
    composition_hash: str,
) -> FullRunManifest:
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
            sequence_id=previous.sequence_id,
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
        scene_exports = export_composed_pointclouds(manifest=scene, run_root=root)
        scene_exports_ref = json_contract_artifact(
            root,
            "scene_exports.json",
            scene_exports_manifest_payload(
                sequence_id=previous.sequence_id,
                config_hash=composition_hash,
                records=scene_exports,
            ),
        )
    full = FullRunManifest(
        sequence_id=previous.sequence_id,
        foundation_run_manifest=file_artifact(
            root,
            root / "run_manifest.json",
            media_type="application/json",
        ),
        correspondence_manifest=file_artifact(
            root,
            root / "correspondence_manifest.json",
            media_type="application/json",
        ),
        grounding_manifest=grounding_ref,
        full_scene_manifest=scene_ref,
        scene_exports_manifest=scene_exports_ref,
        hypotheses=previous.hypotheses,
        grounding=grounding_records,
        scene_exports=scene_exports,
        foundation_config_hash=previous.foundation_config_hash,
        correspondence_config_hash=previous.correspondence_config_hash,
        grounding_config_hash=grounding_hash,
        composition_config_hash=composition_hash,
        pose_initialization_manifest=previous.pose_initialization_manifest,
        schema_version=previous.schema_version,
    )
    json_contract_artifact(root, "full_run_manifest.json", full)
    return full
