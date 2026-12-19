"""Sequence orchestration for Object-Aware Scene Decomposition."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from cog4d.backends.moge2 import predict_background
from cog4d.config import PipelineConfig
from cog4d.contracts import (
    CompletionCandidate,
    FrameRecord,
    GeometryFrame,
    GeometryManifest,
    GeometrySequence,
    ObjectQueries,
    ObjectTrackRecord,
    ObservationStatus,
    PointCloudArtifact,
    ReferenceCandidate,
    ReferenceDecision,
    ReferencePolicy,
    ReferenceStatus,
    SceneDecompositionManifest,
    SequenceManifest,
    TrackArtifact,
    TrackManifest,
    TrackSet,
    TrackStatus,
    json_sha256,
)
from cog4d.decomposition.frame_processing import (
    FrameProcessingResult,
    ObservationState,
    first_background_mask,
    process_frame,
)
from cog4d.decomposition.reference_selection import (
    ReferencePolicy as ReferencePolicyName,
)
from cog4d.decomposition.reference_selection import (
    ReferenceSelection,
    ReferenceSelectionConfig,
    select_reference,
)
from cog4d.grounding import static_fusion
from cog4d.io import (
    atomic_write_json,
    json_contract_artifact,
    point_cloud_artifact,
    safe_artifact_path,
    sha256_file,
)


@dataclass(frozen=True)
class DecompositionResult:
    manifest: SceneDecompositionManifest
    geometry_manifest: GeometryManifest
    track_manifest: TrackManifest
    completion_candidates: dict[int, tuple[CompletionCandidate, ...]]
    pose_candidates: dict[int, tuple[CompletionCandidate, ...]]


def _validate_backend_order(
    sequence: SequenceManifest,
    geometry: GeometrySequence,
    tracks: TrackSet,
    queries: ObjectQueries,
) -> None:
    queries.validate_against(sequence)
    if (
        geometry.sequence_id != sequence.sequence_id
        or tracks.sequence_id != sequence.sequence_id
    ):
        raise ValueError("All backend payloads must target the input sequence")
    if tuple(frame.frame_id for frame in geometry.frames) != sequence.ordered_frame_ids:
        raise ValueError("Geometry backend changed the sequence frame order")
    for track in tracks.tracks:
        if track.camera_id != sequence.camera_id:
            raise ValueError(f"Track {track.track_uid} targets a different camera")


def _selection_contract(
    track_id: int,
    track_uid: str,
    selection: ReferenceSelection,
) -> ReferenceDecision:
    candidates = tuple(
        ReferenceCandidate(
            frame_id=row.candidate.frame_id,
            frame_index=row.candidate.frame_index,
            accepted=row.eligible,
            valid_support=row.valid_support,
            valid_ratio=row.valid_ratio,
            excluded_overlap=row.candidate.excluded_overlap_ratio,
            border_truncated=row.reason == "border_truncated",
            reason_code=(
                "matching_support_fallback"
                if row.eligible
                and row.candidate.matching_valid_support is not None
                and row.valid_support != row.candidate.confidence_valid_support
                else row.reason or None
            ),
            mask_pixels=row.candidate.mask_pixels,
            geometry_valid_support=row.candidate.geometry_valid_support,
            confidence_valid_support=row.candidate.confidence_valid_support,
            border_band_ratio=row.candidate.border_band_ratio,
            bbox_touched_sides=row.candidate.bbox_touched_sides,
            suppressed=row.candidate.suppressed,
            mask_available=row.candidate.mask_available,
            pointmap_available=row.candidate.pointmap_available,
            shape_matches=row.candidate.shape_matches,
        )
        for row in selection.evaluations
    )
    selected = selection.status == "selected"
    return ReferenceDecision(
        track_id=track_id,
        track_uid=track_uid,
        policy=ReferencePolicy(selection.policy),
        status=ReferenceStatus.SELECTED if selected else ReferenceStatus.REJECTED,
        candidates=candidates,
        preferred_reference_frame=selection.preferred_frame_id,
        preferred_reference_index=selection.preferred_frame_index,
        ordered_eligible_frame_ids=selection.ordered_eligible_frame_ids
        if selected
        else (),
        reason_code=None if selected else selection.reason,
    )


def _track_outputs(
    *,
    tracks: TrackSet,
    states: dict[int, list[ObservationState]],
    config: PipelineConfig,
) -> tuple[
    tuple[ObjectTrackRecord, ...],
    tuple[ReferenceDecision, ...],
    dict[int, tuple[CompletionCandidate, ...]],
    dict[int, tuple[CompletionCandidate, ...]],
]:
    records: list[ObjectTrackRecord] = []
    decisions: list[ReferenceDecision] = []
    completion: dict[int, tuple[CompletionCandidate, ...]] = {}
    pose: dict[int, tuple[CompletionCandidate, ...]] = {}
    selection_config = ReferenceSelectionConfig(
        min_track_frames=config.min_track_frames,
        min_track_consecutive_frames=config.min_consecutive_frames,
        min_valid_support=config.min_support,
    )
    for track in tracks.tracks:
        track_states = states[track.track_id]
        selection = select_reference(
            [state.reference for state in track_states],
            policy=cast(ReferencePolicyName, config.reference_policy),
            config=selection_config,
            track_label=track.semantic_label,
            reference_fallback=config.reference_fallback,
        )
        decisions.append(
            _selection_contract(track.track_id, track.track_uid, selection)
        )
        selected = selection.status == "selected"
        records.append(
            ObjectTrackRecord(
                track_id=track.track_id,
                track_uid=track.track_uid,
                query_id=track.query_id,
                camera_id=track.camera_id,
                status=TrackStatus.SELECTED if selected else TrackStatus.REJECTED,
                observations=tuple(state.record for state in track_states),
                semantic_label=track.semantic_label,
                track_token=track.track_token,
                reason_code=None if selected else selection.reason,
            )
        )
        if selected:
            by_frame = {
                state.completion_candidate.frame_id: state.completion_candidate
                for state in track_states
            }
            completion[track.track_id] = tuple(
                by_frame[frame_id] for frame_id in selection.ordered_eligible_frame_ids
            )
            pose[track.track_id] = tuple(
                state.completion_candidate
                for state in track_states
                if state.record.status is ObservationStatus.ACCEPTED
            )
    return tuple(records), tuple(decisions), completion, pose


def _write_environment(
    sequence: SequenceManifest,
    geometry: GeometrySequence,
    frame_results: list[FrameProcessingResult],
    config: PipelineConfig,
    output_root: Path,
) -> PointCloudArtifact:
    first = geometry.frames[0]
    points = frame_results[0].environment_points
    colors = frame_results[0].environment_colors
    if not config.fixed_camera_background:
        points = np.concatenate([r.environment_points for r in frame_results], axis=0)
        colors = np.concatenate([r.environment_colors for r in frame_results], axis=0)
    else:
        if len(points) < 3:
            raise ValueError("Insufficient first-frame background support")
        z = (points - first.c2w[:3, 3]) @ first.c2w[:3, 2]
        depth = float(np.median(z))
        centers = np.asarray([r.c2w[:3, 3] for r in geometry.frames], dtype=np.float64)
        drift = np.linalg.norm(np.ptp(centers, axis=0))
        if not np.isfinite(depth) or depth <= 0 or drift > 0.03 * depth:
            raise ValueError("Expected a fixed camera with finite depth")
    if config.background_fusion is not None:
        excluded = frame_results[0].partition.background_exclusion
        mask = safe_artifact_path(output_root, excluded.path)
        if sha256_file(mask) != excluded.sha256:
            raise ValueError("Background exclusion mask changed during decomposition")
        valid = first_background_mask(
            first.pointmap, first.world_points, np.load(mask, allow_pickle=False)
        )
        if len(points) != int(valid.sum()) or len(colors) != len(points):
            raise ValueError("Background pixels and colors are not aligned")
        frame = sequence.frames[0]
        aux, metadata = predict_background(frame, config.background_fusion)
        points, ratio = static_fusion.fuse_background(
            first.pointmap, aux, valid, first.c2w.astype(np.float64)
        )
        algorithm = "fixed_camera_rgb_fusion_v1"
        diagnostics: dict[str, object] = {}
        if config.fusion_min_confidence is not None:
            # Match the standalone export. Scale uses all valid background rays.
            keep = static_fusion.fused_background_mask(
                valid, first.confidence, config.fusion_min_confidence
            )
            if np.count_nonzero(keep) < 3:
                raise ValueError("Insufficient static support after confidence filter")
            algorithm = "fixed_camera_confidence_fusion_v1"
            confidence = frame_results[0].geometry.confidence_probability
            diagnostics.update(
                count_before_filter=len(points),
                fusion_min_confidence=config.fusion_min_confidence,
                confidence_sha256=confidence.sha256,
            )
            points, colors = points[keep], colors[keep]
        atomic_write_json(
            output_root / "diagnostics/background_fusion.json",
            dict(
                algorithm=algorithm,
                auxiliary=metadata,
                rgb_sha256=frame.sha256,
                frame_id=frame.frame_id,
                depth_ratio=ratio,
                count=len(points),
                exclusion_sha256=excluded.sha256,
                primary_sha256=frame_results[0].geometry.local_raw.sha256,
                fusion_kernel=sha256_file(Path(static_fusion.__file__)),
                **diagnostics,
            ),
        )
    return point_cloud_artifact(
        output_root,
        "background/unowned_observed_environment.ply",
        points,
        first.coordinate,
        colors=colors,
    )


def run_scene_decomposition(
    *,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    geometry: GeometrySequence,
    tracks: TrackSet,
    config: PipelineConfig,
    config_hash: str,
    output_root: Path,
) -> DecompositionResult:
    """Materialize sequence geometry, object tracks, and reference decisions."""

    _validate_backend_order(sequence, geometry, tracks, queries)
    if config.fixed_camera_background:
        cameras = np.asarray([item.c2w for item in geometry.frames], dtype=np.float64)
        if np.ptp(cameras[:, :3, :3], axis=0).max() > 0.03 or any(
            frame.coordinate != geometry.frames[0].coordinate
            for frame in geometry.frames
        ):
            raise ValueError("Expected a fixed camera in a shared world frame")
    input_hash = json_sha256(sequence)
    states: dict[int, list[ObservationState]] = {
        track.track_id: [] for track in tracks.tracks
    }
    frame_inputs = tuple(zip(sequence.frames, geometry.frames, strict=True))

    def process_pair(
        pair: tuple[FrameRecord, GeometryFrame],
    ) -> FrameProcessingResult:
        frame, geometry_frame = pair
        return process_frame(
            frame=frame,
            geometry=geometry_frame,
            tracks=tracks,
            config=config,
            output_root=output_root,
        )

    if config.decomposition_workers == 1:
        frame_results = [process_pair(pair) for pair in frame_inputs]
    else:
        with ThreadPoolExecutor(
            max_workers=min(config.decomposition_workers, len(frame_inputs)),
            thread_name_prefix="cog4d-decomposition",
        ) as executor:
            frame_results = list(executor.map(process_pair, frame_inputs))
    for result in frame_results:
        for state in result.observations:
            states[state.track_id].append(state)

    track_records, decisions, completion_candidates, pose_candidates = _track_outputs(
        tracks=tracks,
        states=states,
        config=config,
    )
    geometry_manifest = GeometryManifest(
        sequence.sequence_id,
        tuple(result.geometry for result in frame_results),
        geometry.backend,
        input_hash,
        config_hash,
    )
    geometry_ref = json_contract_artifact(
        output_root, "geometry_manifest.json", geometry_manifest
    )
    track_manifest = TrackManifest(
        sequence.sequence_id,
        track_records,
        decisions,
        tracks.backend,
        input_hash,
        config_hash,
        tracks.staged_frames,
    )
    track_ref = json_contract_artifact(
        output_root, "track_manifest.json", track_manifest
    )
    environment_artifact = _write_environment(
        sequence, geometry, frame_results, config, output_root
    )
    track_artifacts = tuple(
        TrackArtifact(
            track.track_id,
            track.track_uid,
            tuple(state.raw_local for state in states[track.track_id]),
            tuple(state.raw_world for state in states[track.track_id]),
            tuple(state.owned_local for state in states[track.track_id])
            if config.ownership_enabled
            else (),
            tuple(state.owned_world for state in states[track.track_id])
            if config.ownership_enabled
            else (),
        )
        for track in tracks.tracks
    )
    manifest = SceneDecompositionManifest(
        sequence.sequence_id,
        geometry_ref,
        track_ref,
        tuple(result.partition for result in frame_results),
        track_artifacts,
        environment_artifact,
        input_hash,
        config_hash,
    )
    json_contract_artifact(output_root, "scene_decomposition.json", manifest)
    return DecompositionResult(
        manifest,
        geometry_manifest,
        track_manifest,
        completion_candidates,
        pose_candidates,
    )
