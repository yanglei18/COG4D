"""Validation, conversion, and cache helpers for SAM3D pose cues."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from cog4d.contracts import (
    BackendProvenance,
    CanonicalObjectRecord,
    CompletionCandidate,
    CompletionManifest,
    FrameRecord,
    GeometryFrame,
    GeometrySequence,
    PoseCueSource,
    PoseCueStatus,
    PoseInitializationCandidate,
    PoseInitializationOutcome,
    Sam3DPoseCue,
    SceneDecompositionManifest,
    SequenceManifest,
    TrackManifest,
    TrackSet,
    json_sha256,
)
from cog4d.contracts.completion import SEED_POLICY_VERSION
from cog4d.contracts.transforms import Matrix3
from cog4d.correspondence import sam3d_pose_to_scene_seed
from cog4d.full_config import FullCog4DConfig


def validate_pose_stage_inputs(
    *,
    sequence: SequenceManifest,
    geometry: GeometrySequence,
    tracks: TrackSet,
    track_manifest: TrackManifest,
    completion: CompletionManifest,
    decomposition: SceneDecompositionManifest,
) -> None:
    sequence_ids = {
        sequence.sequence_id,
        geometry.sequence_id,
        tracks.sequence_id,
        track_manifest.sequence_id,
        completion.sequence_id,
        decomposition.sequence_id,
    }
    if len(sequence_ids) != 1:
        raise ValueError("pose initialization inputs target different sequences")
    geometry_ids = tuple(item.frame_id for item in geometry.frames)
    if geometry_ids != sequence.ordered_frame_ids:
        raise ValueError("pose initialization geometry order differs from sequence")


def reference_pose_candidate(
    completed: CanonicalObjectRecord,
    candidates: tuple[CompletionCandidate, ...],
) -> CompletionCandidate:
    reference = next(
        (
            item
            for item in candidates
            if item.frame_id == completed.actual_reference_frame
        ),
        None,
    )
    if reference is None:
        raise ValueError(
            f"completed track {completed.track_uid} has no accepted reference input"
        )
    return reference


def to_pose_candidate(
    candidate: CompletionCandidate,
    frame: FrameRecord,
) -> PoseInitializationCandidate:
    if not candidate.has_artifact_inputs:
        raise ValueError(f"pose candidate {candidate.frame_id} lacks artifacts")
    return PoseInitializationCandidate(
        frame_id=candidate.frame_id,
        frame_index=candidate.frame_index,
        timestamp_seconds=(
            float(frame.timestamp)
            if frame.timestamp is not None
            else float(candidate.frame_index)
        ),
        rgb_path=str(candidate.rgb_path),
        mask_path=str(candidate.mask_path),
        pointmap_path=str(candidate.pointmap_path),
        rgb_sha256=str(candidate.rgb_sha256),
        mask_sha256=str(candidate.mask_sha256),
        pointmap_sha256=str(candidate.pointmap_sha256),
    )


def completion_reference_cue(
    *,
    sequence: SequenceManifest,
    completed: CanonicalObjectRecord,
    candidate: CompletionCandidate,
    geometry: GeometryFrame,
    backend: BackendProvenance,
) -> Sam3DPoseCue:
    if completed.mesh is None or completed.transform is None:
        raise ValueError("SAM3D completion reference lacks mesh or pose transform")
    pose = sam3d_pose_to_scene_seed(
        rotation_camera=completed.transform.rotation,
        translation_camera=completed.transform.translation,
        canonical_coordinate=completed.mesh.coordinate,
        observation_c2w=geometry.c2w,
    )
    frame = sequence.frame(candidate.frame_id)
    return Sam3DPoseCue(
        sequence_id=sequence.sequence_id,
        track_id=completed.track_id,
        track_uid=completed.track_uid,
        frame_id=candidate.frame_id,
        frame_index=candidate.frame_index,
        timestamp_seconds=(
            float(frame.timestamp)
            if frame.timestamp is not None
            else float(candidate.frame_index)
        ),
        source=PoseCueSource.COMPLETION_REFERENCE,
        status=PoseCueStatus.SUCCESS,
        rotation_camera=completed.transform.rotation,
        translation_camera=completed.transform.translation,
        rotation_scene=_matrix3(pose.rotation),
        translation_scene=_vector3(pose.translation),
        canonical_conversion_version=completed.mesh.coordinate.conversion_version,
        input_sha256=json_sha256(candidate),
        backend_provenance_sha256=json_sha256(backend),
    )


def outcome_pose_cue(
    *,
    sequence_id: str,
    track_id: int,
    track_uid: str,
    outcome: PoseInitializationOutcome,
    candidate: PoseInitializationCandidate,
    completed: CanonicalObjectRecord,
    geometry: GeometryFrame,
    input_sha256: str,
    backend: BackendProvenance,
) -> Sam3DPoseCue:
    if completed.mesh is None:
        raise ValueError("successful completion lost its canonical mesh")
    if outcome.status is PoseCueStatus.FAILED:
        return Sam3DPoseCue(
            sequence_id=sequence_id,
            track_id=track_id,
            track_uid=track_uid,
            frame_id=candidate.frame_id,
            frame_index=candidate.frame_index,
            timestamp_seconds=candidate.timestamp_seconds,
            source=PoseCueSource.SAM3D_STAGE1,
            status=PoseCueStatus.FAILED,
            rotation_camera=None,
            translation_camera=None,
            rotation_scene=None,
            translation_scene=None,
            canonical_conversion_version=completed.mesh.coordinate.conversion_version,
            input_sha256=input_sha256,
            backend_provenance_sha256=json_sha256(backend),
            diagnostic_message=outcome.diagnostic_message,
        )
    pose = sam3d_pose_to_scene_seed(
        rotation_camera=outcome.rotation_camera,
        translation_camera=outcome.translation_camera,
        canonical_coordinate=completed.mesh.coordinate,
        observation_c2w=geometry.c2w,
    )
    return Sam3DPoseCue(
        sequence_id=sequence_id,
        track_id=track_id,
        track_uid=track_uid,
        frame_id=candidate.frame_id,
        frame_index=candidate.frame_index,
        timestamp_seconds=candidate.timestamp_seconds,
        source=PoseCueSource.SAM3D_STAGE1,
        status=PoseCueStatus.SUCCESS,
        rotation_camera=outcome.rotation_camera,
        translation_camera=outcome.translation_camera,
        rotation_scene=_matrix3(pose.rotation),
        translation_scene=_vector3(pose.translation),
        canonical_conversion_version=completed.mesh.coordinate.conversion_version,
        input_sha256=input_sha256,
        backend_provenance_sha256=json_sha256(backend),
    )


def validate_backend_identity(
    actual: BackendProvenance,
    expected: BackendProvenance,
) -> None:
    if replace(actual, config_hash=None) != replace(expected, config_hash=None):
        raise ValueError("pose backend differs from completion backend provenance")


def pose_input_hash(
    *,
    candidate: PoseInitializationCandidate,
    completed: CanonicalObjectRecord,
    geometry: GeometryFrame,
    backend: BackendProvenance,
    config: FullCog4DConfig,
) -> str:
    if completed.mesh is None:
        raise ValueError("pose cache identity requires a completed canonical mesh")
    return json_sha256(
        {
            "frame_id": candidate.frame_id,
            "random_seed": config.foundation.pipeline.random_seed,
            "seed_policy_version": SEED_POLICY_VERSION,
            "frame_index": candidate.frame_index,
            "rgb_sha256": candidate.rgb_sha256,
            "mask_sha256": candidate.mask_sha256,
            "pointmap_sha256": candidate.pointmap_sha256,
            "observation_c2w": np.asarray(
                geometry.c2w,
                dtype=np.float64,
            ).tolist(),
            "backend_provenance": backend,
            "checkpoint_id": completed.checkpoint_id,
            "stage1_inference_steps": (
                config.pose_initialization.stage1_inference_steps
            ),
            "canonical_conversion_version": (
                completed.mesh.coordinate.conversion_version
            ),
        }
    )


def load_cached_pose_cue(
    *,
    output_root: Path,
    sequence_id: str,
    track_id: int,
    track_uid: str,
    candidate: PoseInitializationCandidate,
    completed: CanonicalObjectRecord,
    backend: BackendProvenance,
    input_sha256: str,
) -> Sam3DPoseCue | None:
    if completed.mesh is None:
        return None
    path = (
        output_root / "pose_initialization" / track_uid / f"{candidate.frame_id}.json"
    )
    if not path.is_file():
        return None
    try:
        cue = Sam3DPoseCue.read_json(path)
    except (OSError, TypeError, ValueError):
        return None
    expected_identity = (
        sequence_id,
        track_id,
        track_uid,
        candidate.frame_id,
        candidate.frame_index,
    )
    actual_identity = (
        cue.sequence_id,
        cue.track_id,
        cue.track_uid,
        cue.frame_id,
        cue.frame_index,
    )
    if (
        actual_identity != expected_identity
        or cue.source is not PoseCueSource.SAM3D_STAGE1
        or cue.status is not PoseCueStatus.SUCCESS
        or cue.input_sha256 != input_sha256
        or cue.canonical_conversion_version
        != completed.mesh.coordinate.conversion_version
        or cue.backend_provenance_sha256 != json_sha256(backend)
    ):
        return None
    return cue


def _matrix3(value: object) -> Matrix3:
    array = np.asarray(value, dtype=np.float64)
    return (
        (float(array[0, 0]), float(array[0, 1]), float(array[0, 2])),
        (float(array[1, 0]), float(array[1, 1]), float(array[1, 2])),
        (float(array[2, 0]), float(array[2, 1]), float(array[2, 2])),
    )


def _vector3(value: object) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=np.float64).reshape(3)
    return float(array[0]), float(array[1]), float(array[2])


__all__ = [
    "completion_reference_cue",
    "load_cached_pose_cue",
    "outcome_pose_cue",
    "pose_input_hash",
    "reference_pose_candidate",
    "to_pose_candidate",
    "validate_backend_identity",
    "validate_pose_stage_inputs",
]
