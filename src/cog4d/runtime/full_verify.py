"""Strict terminal verification for the complete COG4D provenance graph."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from cog4d.contracts import (
    LEGACY_FULL_RUN_SCHEMA_VERSION,
    ArrayArtifact,
    CanonicalObjectRecord,
    CompletionManifest,
    CompletionStatus,
    CorrespondenceHypothesis,
    FileArtifact,
    FullRunManifest,
    FullSceneManifest,
    GroundedTrack,
    HypothesisArtifactRecord,
    JsonContract,
    ObservationStatus,
    PairMatchPayload,
    PointCloudArtifact,
    PoseCueSource,
    PoseCueStatus,
    PoseInitializationManifest,
    RenderInitializationSource,
    RunManifest,
    Sam3DPoseCue,
    SceneDecompositionManifest,
    SequenceManifest,
    TrackManifest,
    correspondence_manifest_payload,
    full_run_complete_payload,
    grounding_manifest_payload,
    json_sha256,
    scene_exports_manifest_payload,
)
from cog4d.io.artifacts import load_json, load_npy, safe_artifact_path, sha256_file
from cog4d.io.mesh import read_ply_counts
from cog4d.runtime.grounding_outcome_verify import (
    grounding_outcome_errors,
    read_grounding_config,
    read_grounding_outcomes,
)
from cog4d.runtime.scene_export_verify import (
    legacy_scene_export_payload_errors,
    scene_export_metadata_errors,
)
from cog4d.runtime.verify import VerificationReport, verify_run

Artifact = FileArtifact | ArrayArtifact | PointCloudArtifact
ContractT = TypeVar("ContractT", bound=JsonContract)


def _walk_artifacts(value: Any) -> Iterable[Artifact]:
    if isinstance(value, FileArtifact | ArrayArtifact | PointCloudArtifact):
        yield value
        return
    if is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            yield from _walk_artifacts(getattr(value, item.name))
    elif isinstance(value, tuple | list):
        for item in value:
            yield from _walk_artifacts(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_artifacts(item)


def _artifact_errors(root: Path, values: Iterable[Any]) -> tuple[int, list[str]]:
    errors: list[str] = []
    declared: dict[str, Artifact] = {}
    for value in values:
        for artifact in _walk_artifacts(value):
            previous = declared.get(artifact.path)
            if previous is not None:
                if previous != artifact:
                    errors.append(
                        f"conflicting declarations for artifact: {artifact.path}"
                    )
                continue
            declared[artifact.path] = artifact
            try:
                path = safe_artifact_path(root, artifact.path)
            except ValueError as error:
                errors.append(str(error))
                continue
            if not path.is_file():
                errors.append(f"missing artifact: {artifact.path}")
                continue
            if sha256_file(path) != artifact.sha256:
                errors.append(f"artifact hash mismatch: {artifact.path}")
                continue
            if isinstance(artifact, FileArtifact):
                if (
                    artifact.byte_count is not None
                    and path.stat().st_size != artifact.byte_count
                ):
                    errors.append(f"artifact byte count mismatch: {artifact.path}")
            elif isinstance(artifact, ArrayArtifact):
                try:
                    array = load_npy(path)
                    if tuple(int(item) for item in array.shape) != artifact.shape:
                        errors.append(f"array shape mismatch: {artifact.path}")
                    if np.dtype(array.dtype) != np.dtype(artifact.dtype):
                        errors.append(f"array dtype mismatch: {artifact.path}")
                except (OSError, TypeError, ValueError) as error:
                    errors.append(f"invalid array artifact {artifact.path}: {error}")
            else:
                try:
                    points, _ = read_ply_counts(path)
                    if points != artifact.point_count:
                        errors.append(f"point-cloud count mismatch: {artifact.path}")
                except (OSError, ValueError) as error:
                    errors.append(f"invalid point cloud {artifact.path}: {error}")
    return len(declared), errors


def _read_contract(
    root: Path,
    artifact: FileArtifact,
    contract_type: type[ContractT],
) -> ContractT:
    return contract_type.read_json(safe_artifact_path(root, artifact.path))


def _identity(record: HypothesisArtifactRecord) -> tuple[object, ...]:
    return (
        record.sequence_id,
        record.track_uid,
        record.frame_id,
        record.frame_index,
        record.candidate_index,
    )


def _hypothesis_errors(
    root: Path,
    manifest: FullRunManifest,
) -> tuple[
    dict[
        str,
        tuple[
            HypothesisArtifactRecord,
            PairMatchPayload,
            CorrespondenceHypothesis,
        ],
    ],
    list[str],
]:
    errors: list[str] = []
    loaded: dict[
        str,
        tuple[
            HypothesisArtifactRecord,
            PairMatchPayload,
            CorrespondenceHypothesis,
        ],
    ] = {}
    for record in manifest.hypotheses:
        try:
            pair = _read_contract(root, record.pair_match_payload, PairMatchPayload)
            hypothesis = _read_contract(
                root,
                record.correspondence_hypothesis,
                CorrespondenceHypothesis,
            )
        except (OSError, TypeError, ValueError) as error:
            errors.append(
                "invalid correspondence contracts for "
                f"{record.track_uid}/{record.frame_id}/"
                f"{record.candidate_index}: {error}"
            )
            continue
        pair_digest = json_sha256(pair)
        hypothesis_digest = json_sha256(hypothesis)
        if pair_digest != record.pair_match_payload_sha256:
            errors.append("pair-match canonical digest differs from hypothesis record")
        if hypothesis_digest != record.hypothesis_sha256:
            errors.append("hypothesis canonical digest differs from hypothesis record")
        if hypothesis.pair_match_payload_sha256 != pair_digest:
            errors.append("correspondence hypothesis references a different pair match")
        if pair.backend.config_hash != manifest.correspondence_config_hash:
            errors.append("pair matcher uses a different correspondence configuration")
        if hypothesis.backend.config_hash != manifest.correspondence_config_hash:
            errors.append(
                "correspondence lifting uses a different correspondence configuration"
            )
        if hypothesis.backend != pair.backend:
            errors.append("matching and lifting backend provenance disagree")
        request_identity = (
            pair.request.sequence_id,
            pair.request.track_uid,
            pair.request.frame_id,
            pair.request.frame_index,
            pair.request.candidate_index,
        )
        hypothesis_identity = (
            hypothesis.sequence_id,
            hypothesis.track_uid,
            hypothesis.frame_id,
            hypothesis.frame_index,
            hypothesis.candidate_index,
        )
        if request_identity != _identity(record):
            errors.append("pair-match request identity differs from hypothesis record")
        if hypothesis_identity != _identity(record):
            errors.append(
                "lifted correspondence identity differs from hypothesis record"
            )
        _check_point_index(root, record, pair, hypothesis, errors)
        _check_hypothesis_arrays(root, hypothesis, errors)
        if hypothesis_digest in loaded:
            errors.append("duplicate loaded correspondence hypothesis digest")
        else:
            loaded[hypothesis_digest] = (record, pair, hypothesis)
    return loaded, errors


def _check_point_index(
    root: Path,
    record: HypothesisArtifactRecord,
    pair: PairMatchPayload,
    hypothesis: CorrespondenceHypothesis,
    errors: list[str],
) -> None:
    expected_shape = tuple(reversed(pair.request.rendering_grid.processed_resolution))
    if record.rendering_point_index.shape != expected_shape:
        errors.append("rendering point-index shape differs from rendering grid")
        return
    try:
        point_index = load_npy(
            safe_artifact_path(root, record.rendering_point_index.path)
        )
    except (OSError, ValueError) as error:
        errors.append(f"invalid rendering point-index array: {error}")
        return
    if not np.issubdtype(point_index.dtype, np.integer):
        errors.append("rendering point-index array is not integral")
        return
    if np.any(point_index < -1):
        errors.append("rendering point-index uses values below the invalid sentinel -1")
    if pair.request.rendering_validity is not None:
        try:
            validity = load_npy(
                safe_artifact_path(root, pair.request.rendering_validity.path)
            ).squeeze()
            if validity.shape != point_index.shape:
                errors.append("rendering validity shape differs from point-index shape")
            elif not np.array_equal(validity.astype(np.bool_), point_index >= 0):
                errors.append("rendering validity disagrees with point-index sentinel")
        except (OSError, ValueError) as error:
            errors.append(f"invalid rendering-validity array: {error}")
    for artifact in (
        record.observation_source_pixels,
        record.rendering_pixels,
    ):
        if artifact is not None and artifact.shape[0] != hypothesis.support_count:
            errors.append("lifted 2D endpoints disagree with 3D support_count")


def _check_hypothesis_arrays(
    root: Path,
    hypothesis: CorrespondenceHypothesis,
    errors: list[str],
) -> None:
    arrays: dict[str, np.ndarray] = {}
    for name, artifact in (
        ("canonical_points", hypothesis.canonical_points),
        ("scene_points", hypothesis.scene_points),
        ("weights", hypothesis.weights),
    ):
        try:
            array = load_npy(safe_artifact_path(root, artifact.path))
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"invalid hypothesis {name} array: {error}")
            continue
        arrays[name] = array
        if tuple(int(item) for item in array.shape) != artifact.shape:
            errors.append(f"hypothesis {name} shape differs from its artifact record")
        if not np.issubdtype(array.dtype, np.floating):
            errors.append(f"hypothesis {name} array is not floating point")
            continue
        if not np.isfinite(array).all():
            errors.append(f"hypothesis {name} array contains non-finite values")

    canonical = arrays.get("canonical_points")
    scene = arrays.get("scene_points")
    weights = arrays.get("weights")
    expected_points_shape = (hypothesis.support_count, 3)
    if canonical is not None and canonical.shape != expected_points_shape:
        errors.append("canonical correspondence array disagrees with support_count")
    if scene is not None and scene.shape != expected_points_shape:
        errors.append("scene correspondence array disagrees with support_count")
    if weights is None:
        return
    if weights.shape not in {
        (hypothesis.support_count,),
        (hypothesis.support_count, 1),
    }:
        errors.append("correspondence weights array disagrees with support_count")
        return
    if not np.issubdtype(weights.dtype, np.floating) or not np.isfinite(weights).all():
        return
    if np.any(weights < 0.0):
        errors.append("correspondence weights contain negative values")
    actual_mean = float(np.mean(weights, dtype=np.float64))
    if not np.isclose(
        actual_mean,
        hypothesis.mean_confidence,
        rtol=1e-7,
        atol=1e-8,
    ):
        errors.append("hypothesis mean_confidence differs from persisted weights")


def _grounding_errors(
    root: Path,
    manifest: FullRunManifest,
    hypotheses: dict[
        str,
        tuple[
            HypothesisArtifactRecord,
            PairMatchPayload,
            CorrespondenceHypothesis,
        ],
    ],
) -> tuple[dict[int, GroundedTrack], list[str]]:
    errors: list[str] = []
    loaded: dict[int, GroundedTrack] = {}
    for record in manifest.grounding:
        try:
            track = _read_contract(root, record.grounded_track, GroundedTrack)
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"invalid grounded track {record.track_uid}: {error}")
            continue
        digest = json_sha256(track)
        if digest != record.grounded_track_sha256:
            errors.append("grounded-track canonical digest differs from record")
        if (
            track.sequence_id,
            track.track_id,
            track.track_uid,
        ) != (record.sequence_id, record.track_id, record.track_uid):
            errors.append("grounded-track identity differs from grounding record")
        selected = tuple(
            item.hypothesis_sha256 for item in track.trajectory.observations
        )
        if selected != record.selected_hypothesis_sha256s:
            errors.append("grounding record selection differs from pose trajectory")
        if track.grounding_config_hash != manifest.grounding_config_hash:
            errors.append("grounded track uses a different grounding configuration")
        for observation in track.trajectory.observations:
            entry = hypotheses.get(observation.hypothesis_sha256)
            if entry is None:
                errors.append("grounded observation selects a missing hypothesis")
                continue
            hypothesis_record, _, hypothesis = entry
            expected = (
                record.track_id,
                record.track_uid,
                observation.frame_id,
                observation.frame_index,
                observation.selected_candidate_index,
            )
            actual = (
                hypothesis_record.track_id,
                hypothesis_record.track_uid,
                hypothesis.frame_id,
                hypothesis.frame_index,
                hypothesis.candidate_index,
            )
            if actual != expected:
                errors.append(
                    "selected hypothesis differs in track/frame/candidate identity"
                )
            if observation.support_count != hypothesis.support_count:
                errors.append(
                    "grounded support differs from selected hypothesis support"
                )
        if record.track_id in loaded:
            errors.append("duplicate loaded grounded-track ID")
        else:
            loaded[record.track_id] = track
    return loaded, errors


def _pose_initialization_errors(
    root: Path,
    manifest: FullRunManifest,
    foundation: RunManifest,
    hypotheses: dict[
        str,
        tuple[
            HypothesisArtifactRecord,
            PairMatchPayload,
            CorrespondenceHypothesis,
        ],
    ],
) -> tuple[PoseInitializationManifest | None, list[str]]:
    """Close pose-cue provenance over completion, decomposition, and hypotheses."""

    artifact = manifest.pose_initialization_manifest
    if artifact is None:
        return None, []
    errors: list[str] = []
    try:
        pose_manifest = _read_contract(
            root,
            artifact,
            PoseInitializationManifest,
        )
        if foundation.completion_manifest is None:
            raise ValueError("foundation run has no completion manifest")
        if foundation.decomposition_manifest is None:
            raise ValueError("foundation run has no decomposition manifest")
        completion = _read_contract(
            root,
            foundation.completion_manifest,
            CompletionManifest,
        )
        decomposition = _read_contract(
            root,
            foundation.decomposition_manifest,
            SceneDecompositionManifest,
        )
        tracks = _read_contract(
            root,
            decomposition.track_manifest,
            TrackManifest,
        )
    except (OSError, TypeError, ValueError) as error:
        return None, [f"invalid pose-initialization provenance graph: {error}"]
    if pose_manifest.sequence_id != manifest.sequence_id:
        errors.append("pose initialization targets a different sequence")
    if pose_manifest.completion_manifest_sha256 != json_sha256(completion):
        errors.append("pose initialization references a different completion")
    if pose_manifest.decomposition_manifest_sha256 != json_sha256(decomposition):
        errors.append("pose initialization references a different decomposition")
    pose_backend_identity = pose_manifest.backend.to_dict()
    completion_backend_identity = completion.backend.to_dict()
    pose_backend_identity["config_hash"] = None
    completion_backend_identity["config_hash"] = None
    if pose_backend_identity != completion_backend_identity:
        errors.append("pose backend differs from completion backend provenance")

    completed_by_id = {
        item.track_id: item
        for item in completion.objects
        if item.status is CompletionStatus.SUCCESS and item.mesh is not None
    }
    if {item.track_id for item in pose_manifest.tracks} != set(completed_by_id):
        errors.append("pose track set differs from successful completed tracks")
    persisted_by_id = {item.track_id: item for item in tracks.tracks}
    for pose_track in pose_manifest.tracks:
        completed = completed_by_id.get(pose_track.track_id)
        persisted = persisted_by_id.get(pose_track.track_id)
        if (
            completed is None
            or completed.mesh is None
            or persisted is None
            or completed.track_uid != pose_track.track_uid
            or persisted.track_uid != pose_track.track_uid
        ):
            errors.append("pose track lacks its matching persisted/completed track")
            continue
        if pose_track.canonical_frame_id != completed.actual_reference_frame:
            errors.append("pose canonical frame differs from completion reference")
        if any(
            cue.canonical_conversion_version
            != completed.mesh.coordinate.conversion_version
            for cue in pose_track.observations
        ):
            errors.append("pose cue coordinate differs from completion mesh")
        accepted_frames = {
            (item.frame_index, item.frame_id)
            for item in persisted.observations
            if item.status is ObservationStatus.ACCEPTED
        }
        cue_frames = {
            (item.frame_index, item.frame_id) for item in pose_track.observations
        }
        if cue_frames != accepted_frames:
            errors.append("pose cues do not exactly cover accepted observations")
    embedded_cues = tuple(
        cue for track in pose_manifest.tracks for cue in track.observations
    )
    pose_backend_sha256 = json_sha256(pose_manifest.backend)
    completion_backend_sha256 = json_sha256(completion.backend)
    if any(
        cue.backend_provenance_sha256
        != (
            completion_backend_sha256
            if cue.source is PoseCueSource.COMPLETION_REFERENCE
            else pose_backend_sha256
        )
        for cue in embedded_cues
    ):
        errors.append("pose cue references a different backend configuration")
    persisted_cues: list[Any] = []
    for cue_artifact in pose_manifest.cue_artifacts:
        try:
            persisted_cues.append(_read_contract(root, cue_artifact, Sam3DPoseCue))
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"invalid persisted pose cue: {error}")
    if tuple(persisted_cues) != embedded_cues:
        errors.append("pose cue artifacts differ from embedded manifest cues")
    cues = {
        json_sha256(cue): cue
        for track in pose_manifest.tracks
        for cue in track.observations
    }
    for record in manifest.hypotheses:
        if record.pose_cue_sha256 is None:
            errors.append("pose-initialized hypothesis omitted its pose-cue digest")
            continue
        cue = cues.get(record.pose_cue_sha256)
        if cue is None:
            errors.append("hypothesis references an unknown pose cue")
            continue
        if cue.status is not PoseCueStatus.SUCCESS:
            errors.append("hypothesis references a failed pose cue")
        if (
            cue.track_id,
            cue.track_uid,
            cue.frame_id,
            cue.frame_index,
        ) != (
            record.track_id,
            record.track_uid,
            record.frame_id,
            record.frame_index,
        ):
            errors.append("hypothesis and pose cue identities disagree")
        loaded = hypotheses.get(record.hypothesis_sha256)
        if loaded is not None:
            _, pair, _ = loaded
            if pair.backend.config_hash != manifest.correspondence_config_hash:
                errors.append(
                    "pose-cue correspondence uses a different full-run configuration"
                )
            if (
                pair.request.render_initialization_source
                is not RenderInitializationSource.SAM3D_STAGE1_POSE_EXTENT_RENDER_SEED
            ):
                errors.append("pose-cue hypothesis uses a different render initializer")
    return pose_manifest, errors


def _scene_errors(
    root: Path,
    manifest: FullRunManifest,
    foundation: RunManifest,
    grounded: dict[int, GroundedTrack],
    hypotheses: dict[
        str,
        tuple[
            HypothesisArtifactRecord,
            PairMatchPayload,
            CorrespondenceHypothesis,
        ],
    ],
) -> tuple[FullSceneManifest | None, list[str]]:
    errors: list[str] = []
    try:
        scene = _read_contract(root, manifest.full_scene_manifest, FullSceneManifest)
        if foundation.decomposition_manifest is None:
            raise ValueError("foundation run has no decomposition manifest")
        if foundation.completion_manifest is None:
            raise ValueError("foundation run has no completion manifest")
        decomposition = _read_contract(
            root,
            foundation.decomposition_manifest,
            SceneDecompositionManifest,
        )
        completion = _read_contract(
            root,
            foundation.completion_manifest,
            CompletionManifest,
        )
        tracks = _read_contract(
            root,
            decomposition.track_manifest,
            TrackManifest,
        )
        sequence = _read_contract(
            root,
            foundation.sequence_manifest,
            SequenceManifest,
        )
    except (OSError, TypeError, ValueError) as error:
        return None, [f"invalid full-scene provenance graph: {error}"]
    if scene.sequence_id != manifest.sequence_id:
        errors.append("full scene targets a different sequence")
    if scene.sequence_manifest_sha256 != foundation.input_manifest_sha256:
        errors.append("full scene references a different input sequence manifest")
    if scene.decomposition_manifest_sha256 != json_sha256(decomposition):
        errors.append("full scene references a different decomposition manifest")
    if scene.completion_manifest_sha256 != json_sha256(completion):
        errors.append("full scene references a different completion manifest")
    if scene.completion_config_hash != manifest.foundation_config_hash:
        errors.append("full scene uses a different completion configuration")
    if scene.grounding_config_hash != manifest.grounding_config_hash:
        errors.append("full scene uses a different grounding configuration")
    if scene.observed_environment != decomposition.unowned_observed_environment:
        errors.append("full scene does not retain the decomposed observed environment")
    scene_frames = tuple(
        (item.frame_index, item.frame_id, item.timestamp_seconds)
        for item in scene.frames
    )
    sequence_frames = tuple(
        (
            item.frame_index,
            item.frame_id,
            (
                float(item.timestamp)
                if item.timestamp is not None
                else float(item.frame_index)
            ),
        )
        for item in sequence.frames
    )
    if scene_frames != sequence_frames:
        errors.append(
            "full-scene frame identities/timestamps differ from the input sequence"
        )
    completed = {
        item.track_id: item
        for item in completion.objects
        if item.status is CompletionStatus.SUCCESS and item.mesh is not None
    }
    errors.extend(_track_closure_errors(completed, tracks, grounded))
    errors.extend(
        grounding_outcome_errors(
            root,
            manifest,
            completed,
            tracks,
            grounded,
            tuple(
                (record, hypothesis) for record, _, hypothesis in hypotheses.values()
            ),
        )
    )
    for track_id, track in grounded.items():
        completed_object = completed.get(track_id)
        if (
            completed_object is None
            or completed_object.track_uid != track.track_uid
            or completed_object.mesh is None
        ):
            errors.append(
                "grounded track identity/mesh does not come from successful completion"
            )
        elif completed_object.mesh != track.canonical_mesh:
            from cog4d.grounding.shape_artifact import validate_shape_link

            try:
                validate_shape_link(root, completed_object.mesh, track, manifest)
            except (ValueError, TypeError, OSError, OverflowError) as error:
                errors.append(
                    "grounded track identity/mesh does not come from successful "
                    f"completion: {error}"
                )
    scene_tracks = {item.track_id: item for item in scene.tracks}
    if set(scene_tracks) != set(grounded):
        errors.append("full scene and grounding manifest contain different tracks")
    else:
        for track_id, track in grounded.items():
            if scene_tracks[track_id] != track:
                errors.append("full scene grounded track differs from track artifact")
    errors.extend(
        _hypothesis_coordinate_errors(
            hypotheses=hypotheses,
            completed=completed,
            scene=scene,
        )
    )
    return scene, errors


def _track_closure_errors(
    completed: dict[int, CanonicalObjectRecord],
    persisted: TrackManifest,
    grounded: dict[int, GroundedTrack],
) -> list[str]:
    errors: list[str] = []
    if not set(grounded).issubset(completed):
        errors.append("grounded tracks are not a subset of successful completions")
    persisted_by_id = {item.track_id: item for item in persisted.tracks}
    for track_id, track in grounded.items():
        completed_object = completed.get(track_id)
        persisted_track = persisted_by_id.get(track_id)
        if (
            completed_object is None
            or persisted_track is None
            or completed_object.track_uid != track.track_uid
            or completed_object.track_uid != persisted_track.track_uid
        ):
            errors.append("grounded track lacks its matching persisted/completed track")
            continue
        accepted_frames = tuple(
            (item.frame_index, item.frame_id)
            for item in persisted_track.observations
            if item.status is ObservationStatus.ACCEPTED
        )
        grounded_frames = tuple(
            (item.frame_index, item.frame_id) for item in track.trajectory.observations
        )
        grounded_set = set(grounded_frames)
        expected_supported_order = tuple(
            item for item in accepted_frames if item in grounded_set
        )
        if (
            not grounded_set.issubset(accepted_frames)
            or grounded_frames != expected_supported_order
        ):
            errors.append(
                "grounded trajectory is not an ordered subset of accepted observations"
            )
    return errors


def _hypothesis_coordinate_errors(
    *,
    hypotheses: dict[
        str,
        tuple[
            HypothesisArtifactRecord,
            PairMatchPayload,
            CorrespondenceHypothesis,
        ],
    ],
    completed: dict[int, CanonicalObjectRecord],
    scene: FullSceneManifest,
) -> list[str]:
    errors: list[str] = []
    for record, _, hypothesis in hypotheses.values():
        completed_object = completed.get(record.track_id)
        if (
            completed_object is None
            or completed_object.mesh is None
            or completed_object.track_uid != record.track_uid
        ):
            errors.append("correspondence hypothesis has no completed canonical object")
            continue
        if hypothesis.canonical_coordinate != completed_object.mesh.coordinate:
            errors.append(
                "hypothesis canonical coordinate differs from completion geometry"
            )
        if hypothesis.scene_coordinate != scene.coordinate:
            errors.append("hypothesis scene coordinate differs from composed scene")
    return errors


def _manifest_envelope_errors(root: Path, manifest: FullRunManifest) -> list[str]:
    expected = [
        (
            manifest.correspondence_manifest,
            correspondence_manifest_payload(
                sequence_id=manifest.sequence_id,
                config_hash=manifest.correspondence_config_hash,
                hypotheses=manifest.hypotheses,
            ),
            "correspondence",
        ),
    ]
    if (
        manifest.schema_version == LEGACY_FULL_RUN_SCHEMA_VERSION
        and manifest.scene_exports_manifest is not None
    ):
        expected.append(
            (
                manifest.scene_exports_manifest,
                scene_exports_manifest_payload(
                    sequence_id=manifest.sequence_id,
                    config_hash=manifest.composition_config_hash,
                    records=manifest.scene_exports,
                ),
                "scene-export",
            )
        )
    errors: list[str] = []
    try:
        actual = load_json(safe_artifact_path(root, manifest.grounding_manifest.path))
        outcomes = read_grounding_outcomes(actual)
        grounding_config = read_grounding_config(actual, manifest.grounding_config_hash)
        payload = grounding_manifest_payload(
            sequence_id=manifest.sequence_id,
            config_hash=manifest.grounding_config_hash,
            records=manifest.grounding,
            outcomes=outcomes,
            grounding_config=None
            if grounding_config is None
            else asdict(grounding_config),
        )
        if actual != payload:
            errors.append("grounding manifest differs from full-run records")
    except (OSError, TypeError, ValueError) as error:
        errors.append(f"invalid grounding manifest: {error}")
    for artifact, payload, label in expected:
        try:
            actual = load_json(safe_artifact_path(root, artifact.path))
            if actual != payload:
                errors.append(f"{label} manifest differs from full-run records")
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"invalid {label} manifest: {error}")
    return errors


def _marker_errors(
    root: Path,
    full_path: Path,
    manifest: FullRunManifest,
    *,
    require_complete: bool,
    scene_frame_count: int | None,
) -> tuple[list[str], list[str]]:
    try:
        marker_path = safe_artifact_path(root, "full_run_complete.json")
    except ValueError as error:
        return [str(error)], []
    if not marker_path.is_file():
        if require_complete:
            return ["missing full_run_complete.json"], []
        return [], ["terminal full-run marker not written yet"]
    try:
        marker = load_json(marker_path)
    except (OSError, ValueError) as error:
        return [f"invalid full_run_complete marker: {error}"], []
    try:
        expected = full_run_complete_payload(
            manifest=manifest,
            full_run_manifest_sha256=sha256_file(full_path),
            scene_frame_count=scene_frame_count,
        )
    except ValueError as error:
        return [f"cannot validate full_run_complete marker: {error}"], []
    marker_errors = (
        [] if marker == expected else ["full_run_complete marker differs from full run"]
    )
    return marker_errors, []


def verify_full_run(
    run_root: Path,
    *,
    require_complete: bool = True,
    verified_foundation: VerificationReport | None = None,
) -> VerificationReport:
    """Verify the foundation run and every complete-4D cross-stage dependency.

    ``verified_foundation`` is an internal same-process fast path: callers may
    reuse the immutable report returned immediately by ``run_v1`` instead of
    hashing the same foundation artifacts again. Standalone verification keeps
    the default and always validates the complete graph from disk.
    """

    root = run_root.resolve()
    foundation_report = (
        verify_run(root, require_complete=True)
        if verified_foundation is None
        else verified_foundation
    )
    errors = list(foundation_report.errors)
    warnings = list(foundation_report.warnings)
    try:
        full_path = safe_artifact_path(root, "full_run_manifest.json")
    except ValueError as error:
        errors.append(str(error))
        return VerificationReport(
            "failed",
            foundation_report.checked_artifacts,
            tuple(errors),
            tuple(warnings),
        )
    if not full_path.is_file():
        errors.append("missing full_run_manifest.json")
        return VerificationReport(
            "failed",
            foundation_report.checked_artifacts,
            tuple(errors),
            tuple(warnings),
        )
    try:
        manifest = FullRunManifest.read_json(full_path)
        foundation_path = safe_artifact_path(
            root, manifest.foundation_run_manifest.path
        )
        if foundation_path != (root / "run_manifest.json").resolve():
            raise ValueError("full run does not reference root run_manifest.json")
        foundation = RunManifest.read_json(foundation_path)
    except (OSError, TypeError, ValueError) as error:
        errors.append(f"invalid full-run manifest graph: {error}")
        return VerificationReport(
            "failed",
            foundation_report.checked_artifacts,
            tuple(errors),
            tuple(warnings),
        )
    if foundation.sequence_id != manifest.sequence_id:
        errors.append("foundation and full run target different sequences")
    if foundation.config_hash != manifest.foundation_config_hash:
        errors.append("foundation and full run use different foundation configurations")

    hypotheses, hypothesis_errors = _hypothesis_errors(root, manifest)
    errors.extend(hypothesis_errors)
    pose_manifest, pose_errors = _pose_initialization_errors(
        root,
        manifest,
        foundation,
        hypotheses,
    )
    errors.extend(pose_errors)
    grounded, grounding_errors = _grounding_errors(root, manifest, hypotheses)
    errors.extend(grounding_errors)
    scene, scene_errors = _scene_errors(
        root,
        manifest,
        foundation,
        grounded,
        hypotheses,
    )
    errors.extend(scene_errors)
    if scene is not None:
        errors.extend(scene_export_metadata_errors(root, scene, manifest))
        if manifest.schema_version == LEGACY_FULL_RUN_SCHEMA_VERSION:
            errors.extend(legacy_scene_export_payload_errors(root, scene, manifest))
    errors.extend(_manifest_envelope_errors(root, manifest))
    manifest_artifacts: tuple[Any, ...] = (
        manifest.foundation_run_manifest,
        manifest.correspondence_manifest,
        manifest.grounding_manifest,
        manifest.full_scene_manifest,
        manifest.pose_initialization_manifest,
        manifest.hypotheses,
        manifest.grounding,
    )
    if manifest.schema_version == LEGACY_FULL_RUN_SCHEMA_VERSION:
        manifest_artifacts += (
            manifest.scene_exports_manifest,
            manifest.scene_exports,
        )
    checked, artifact_errors = _artifact_errors(
        root,
        (
            manifest_artifacts,
            tuple(
                contract
                for _, pair, hypothesis in hypotheses.values()
                for contract in (pair, hypothesis)
            ),
            tuple(grounded.values()),
            scene,
            pose_manifest,
        ),
    )
    errors.extend(artifact_errors)
    marker_errors, marker_warnings = _marker_errors(
        root,
        full_path,
        manifest,
        require_complete=require_complete,
        scene_frame_count=(len(scene.frames) if scene is not None else None),
    )
    errors.extend(marker_errors)
    warnings.extend(marker_warnings)
    status = "verified" if not errors else "failed"
    return VerificationReport(
        status,
        foundation_report.checked_artifacts + checked,
        tuple(errors),
        tuple(warnings),
    )
