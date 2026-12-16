"""Scale-free per-observation pose initialization for object grounding."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from cog4d.backends.base import ObjectPoseInitializerBackend
from cog4d.config import config_hash
from cog4d.contracts import (
    CompletionCandidate,
    CompletionManifest,
    CompletionStatus,
    FileArtifact,
    GeometrySequence,
    ObservationStatus,
    PoseCueStatus,
    PoseInitializationCandidate,
    PoseInitializationManifest,
    PoseInitializationRequest,
    SceneDecompositionManifest,
    SequenceManifest,
    TrackManifest,
    TrackPoseCueRecord,
    TrackSet,
    json_sha256,
)
from cog4d.contracts.completion import SEED_POLICY_VERSION
from cog4d.contracts.pose_initialization import (
    POSE_INITIALIZATION_REQUEST_SCHEMA_VERSION_V2,
)
from cog4d.full_config import FullCog4DConfig
from cog4d.io import json_contract_artifact
from cog4d.pipeline.pose_initialization_support import (
    completion_reference_cue,
    load_cached_pose_cue,
    outcome_pose_cue,
    pose_input_hash,
    reference_pose_candidate,
    to_pose_candidate,
    validate_backend_identity,
    validate_pose_stage_inputs,
)


@dataclass(frozen=True, slots=True)
class PoseInitializationStageResult:
    """Persisted pose manifest and its per-observation diagnostic records."""

    manifest: PoseInitializationManifest
    artifact: FileArtifact
    cue_artifacts: tuple[FileArtifact, ...]


def run_pose_initialization_stage(
    *,
    sequence: SequenceManifest,
    geometry: GeometrySequence,
    tracks: TrackSet,
    track_manifest: TrackManifest,
    completion: CompletionManifest,
    decomposition_manifest: SceneDecompositionManifest,
    pose_candidates: dict[int, tuple[CompletionCandidate, ...]],
    backend: ObjectPoseInitializerBackend,
    config: FullCog4DConfig,
    output_root: Path,
) -> PoseInitializationStageResult:
    """Extract, convert, and persist scale-free SAM3D pose cues."""

    validate_pose_stage_inputs(
        sequence=sequence,
        geometry=geometry,
        tracks=tracks,
        track_manifest=track_manifest,
        completion=completion,
        decomposition=decomposition_manifest,
    )
    if config.pose_initialization.source != "sam3d_stage1_per_observation":
        raise ValueError("pose initialization stage requires the Stage-1 policy")

    pose_hash = config_hash(config.pose_initialization)
    geometry_by_id = {item.frame_id: item for item in geometry.frames}
    frame_by_id = {item.frame_id: item for item in sequence.frames}
    accepted_by_track = {
        item.track_id: {
            (observation.frame_index, observation.frame_id)
            for observation in item.observations
            if observation.status is ObservationStatus.ACCEPTED
        }
        for item in track_manifest.tracks
    }
    completed_by_track = {
        item.track_id: item
        for item in completion.objects
        if item.status is CompletionStatus.SUCCESS and item.mesh is not None
    }

    records: list[TrackPoseCueRecord] = []
    cue_artifacts: list[FileArtifact] = []
    runtime_backend = replace(completion.backend, config_hash=pose_hash)
    for track in tracks.tracks:
        completed = completed_by_track.get(track.track_id)
        if completed is None or completed.mesh is None:
            continue
        candidates = tuple(
            item
            for item in pose_candidates.get(track.track_id, ())
            if (item.frame_index, item.frame_id)
            in accepted_by_track.get(track.track_id, set())
        )
        if not candidates:
            raise RuntimeError(
                "pose candidates lack accepted-observation coverage for "
                f"track {track.track_uid}"
            )
        candidate_identities = {
            (item.frame_index, item.frame_id) for item in candidates
        }
        accepted_identities = accepted_by_track.get(track.track_id, set())
        if candidate_identities != accepted_identities:
            raise RuntimeError(
                "pose candidates lack accepted-observation coverage for "
                f"track {track.track_uid}"
            )
        reference = reference_pose_candidate(completed, candidates)
        reference_cue = completion_reference_cue(
            sequence=sequence,
            completed=completed,
            candidate=reference,
            geometry=geometry_by_id[reference.frame_id],
            backend=completion.backend,
        )
        cues = [reference_cue]
        stage1_candidates = tuple(
            to_pose_candidate(item, frame_by_id[item.frame_id])
            for item in candidates
            if item.frame_id != reference.frame_id
            and item.frame_index % config.pose_initialization.frame_stride == 0
        )
        pending_candidates: list[PoseInitializationCandidate] = []
        for candidate in stage1_candidates:
            input_sha256 = pose_input_hash(
                candidate=candidate,
                completed=completed,
                geometry=geometry_by_id[candidate.frame_id],
                backend=runtime_backend,
                config=config,
            )
            cached = (
                load_cached_pose_cue(
                    output_root=output_root,
                    sequence_id=sequence.sequence_id,
                    track_id=track.track_id,
                    track_uid=track.track_uid,
                    candidate=candidate,
                    completed=completed,
                    backend=runtime_backend,
                    input_sha256=input_sha256,
                )
                if config.pose_initialization.cache_enabled
                else None
            )
            if cached is None:
                pending_candidates.append(candidate)
            else:
                cues.append(cached)
        if pending_candidates:
            pending = tuple(pending_candidates)
            request = PoseInitializationRequest(
                schema_version=POSE_INITIALIZATION_REQUEST_SCHEMA_VERSION_V2,
                random_seed=config.foundation.pipeline.random_seed,
                sequence_id=sequence.sequence_id,
                track_id=track.track_id,
                track_uid=track.track_uid,
                candidates=pending,
                canonical_conversion_version=(
                    completed.mesh.coordinate.conversion_version
                ),
                input_hash=json_sha256(
                    {
                        "candidates": [item.to_dict() for item in pending],
                        "pose_policy": config.pose_initialization,
                        "random_seed": config.foundation.pipeline.random_seed,
                        "seed_policy_version": SEED_POLICY_VERSION,
                    }
                ),
                config_hash=pose_hash,
                checkpoint_id=completed.checkpoint_id,
                stage1_inference_steps=(
                    config.pose_initialization.stage1_inference_steps
                ),
            )
            payload = backend.initialize_poses(request)
            if (
                payload.track_id != track.track_id
                or payload.track_uid != track.track_uid
            ):
                raise RuntimeError("pose backend returned a different track identity")
            validate_backend_identity(payload.backend, completion.backend)
            if payload.backend != runtime_backend:
                raise RuntimeError("pose backend provenance changed between tracks")
            for outcome, candidate in zip(
                payload.outcomes,
                pending,
                strict=True,
            ):
                if (
                    outcome.frame_id,
                    outcome.frame_index,
                    outcome.timestamp_seconds,
                ) != (
                    candidate.frame_id,
                    candidate.frame_index,
                    candidate.timestamp_seconds,
                ):
                    raise RuntimeError(
                        "pose backend returned a different frame identity"
                    )
                cues.append(
                    outcome_pose_cue(
                        sequence_id=sequence.sequence_id,
                        track_id=track.track_id,
                        track_uid=track.track_uid,
                        outcome=outcome,
                        candidate=candidate,
                        completed=completed,
                        geometry=geometry_by_id[candidate.frame_id],
                        input_sha256=pose_input_hash(
                            candidate=candidate,
                            completed=completed,
                            geometry=geometry_by_id[candidate.frame_id],
                            backend=runtime_backend,
                            config=config,
                        ),
                        backend=payload.backend,
                    )
                )
        cues.sort(key=lambda item: (item.frame_index, item.frame_id))
        failed = tuple(item for item in cues if item.status is PoseCueStatus.FAILED)
        if failed and config.pose_initialization.failure_policy == "fail":
            identities = ", ".join(item.frame_id for item in failed)
            raise RuntimeError(f"SAM3D Stage-1 pose failed for frames: {identities}")
        record = TrackPoseCueRecord(
            track_id=track.track_id,
            track_uid=track.track_uid,
            canonical_frame_id=reference.frame_id,
            observations=tuple(cues),
        )
        records.append(record)
        cue_artifacts.extend(
            json_contract_artifact(
                output_root,
                f"pose_initialization/{track.track_uid}/{cue.frame_id}.json",
                cue,
            )
            for cue in record.observations
        )

    manifest = PoseInitializationManifest(
        sequence_id=sequence.sequence_id,
        tracks=tuple(records),
        cue_artifacts=tuple(cue_artifacts),
        backend=runtime_backend,
        completion_manifest_sha256=json_sha256(completion),
        decomposition_manifest_sha256=json_sha256(decomposition_manifest),
        config_hash=pose_hash,
    )
    artifact = json_contract_artifact(
        output_root,
        "pose_initialization_manifest.json",
        manifest,
    )
    return PoseInitializationStageResult(
        manifest=manifest,
        artifact=artifact,
        cue_artifacts=tuple(cue_artifacts),
    )


__all__ = ["PoseInitializationStageResult", "run_pose_initialization_stage"]
