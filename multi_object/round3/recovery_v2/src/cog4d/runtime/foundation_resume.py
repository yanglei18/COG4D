"""Resume correspondence grounding from a verified persisted foundation run."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cog4d.contracts import (
    CompletionCandidate,
    GeometryFrame,
    GeometryManifest,
    GeometrySequence,
    ObjectTrack,
    ObservationStatus,
    SequenceManifest,
    TrackManifest,
    TrackObservation,
    TrackSet,
)
from cog4d.decomposition.pipeline import DecompositionResult
from cog4d.full_config import FullCog4DConfig
from cog4d.pipeline.full import FullRunResult, run_full
from cog4d.pipeline.v1 import V1RunResult
from cog4d.runtime.verify import verify_run
from cog4d.visualization.artifacts import ArtifactLoader, load_visualization_source


def resume_full_from_foundation(
    *,
    run_root: Path,
    config: FullCog4DConfig,
) -> FullRunResult:
    """Continue a verified foundation run without invoking foundation models."""

    root = run_root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"foundation run is not a directory: {root}")
    if (root / "full_run_complete.json").exists():
        raise ValueError("foundation run already has a terminal full-run marker")
    foundation_verification = verify_run(root, require_complete=True)
    if not foundation_verification.ok:
        raise ValueError(
            "foundation artifact verification failed: "
            + "; ".join(foundation_verification.errors)
        )
    source = load_visualization_source(root, stage="scene")
    if source.completion is None:
        raise ValueError("foundation run has no verified completion manifest")

    geometry = _restore_geometry(source.loader, source.geometry)
    tracks = _restore_tracks(source.loader, source.tracks)
    decomposition = DecompositionResult(
        manifest=source.decomposition,
        geometry_manifest=source.geometry,
        track_manifest=source.tracks,
        completion_candidates={},
        pose_candidates=_restore_pose_candidates(
            sequence=source.sequence,
            geometry=source.geometry,
            tracks=source.tracks,
        ),
    )
    foundation = V1RunResult(
        output_root=root,
        run_manifest=source.run_manifest,
        verification=foundation_verification,
        geometry=geometry,
        tracks=tracks,
        decomposition=decomposition,
        completion=source.completion,
    )
    return run_full(
        sequence=source.sequence,
        queries=source.queries,
        config=config,
        output_root=root,
        foundation_result=foundation,
    )


def _restore_pose_candidates(
    *,
    sequence: SequenceManifest,
    geometry: GeometryManifest,
    tracks: TrackManifest,
) -> dict[int, tuple[CompletionCandidate, ...]]:
    """Rebuild accepted Stage-1 inputs from verified persisted artifacts."""

    frames = {item.frame_id: item for item in sequence.frames}
    geometry_frames = {item.frame_id: item for item in geometry.frames}
    result: dict[int, tuple[CompletionCandidate, ...]] = {}
    for track in tracks.tracks:
        candidates: list[CompletionCandidate] = []
        for observation in track.observations:
            if observation.status is not ObservationStatus.ACCEPTED:
                continue
            if observation.raw_mask is None:
                raise ValueError(
                    f"accepted observation {observation.frame_id} has no raw mask"
                )
            frame = frames[observation.frame_id]
            pointmap = geometry_frames[observation.frame_id].local_raw
            candidates.append(
                CompletionCandidate(
                    frame_id=observation.frame_id,
                    frame_index=observation.frame_index,
                    rgb_path=frame.rgb_path,
                    mask_path=observation.raw_mask.path,
                    pointmap_path=pointmap.path,
                    rgb_sha256=frame.sha256,
                    mask_sha256=observation.raw_mask.sha256,
                    pointmap_sha256=pointmap.sha256,
                )
            )
        if candidates:
            result[track.track_id] = tuple(candidates)
    return result


def _restore_geometry(
    loader: ArtifactLoader, manifest: GeometryManifest
) -> GeometrySequence:
    frames = tuple(
        GeometryFrame(
            frame_id=item.frame_id,
            frame_index=item.frame_index,
            pointmap=np.asarray(loader.array(item.local_raw), dtype=np.float32),
            confidence=np.asarray(
                loader.array(item.confidence_probability), dtype=np.float32
            ),
            validity=np.asarray(loader.array(item.validity_mask), dtype=np.bool_),
            c2w=np.asarray(item.t_world_from_camera, dtype=np.float32),
            world_points=np.asarray(loader.array(item.world_raw), dtype=np.float32),
            coordinate=item.coordinate,
            local_coordinate=item.local_coordinate,
            raw_confidence=(
                None
                if item.confidence_raw is None
                else np.asarray(loader.array(item.confidence_raw), dtype=np.float32)
            ),
            source_resolution=item.source_resolution,
            processed_resolution=item.processed_resolution,
        )
        for item in manifest.frames
    )
    return GeometrySequence(
        sequence_id=manifest.sequence_id,
        frames=frames,
        backend=manifest.backend,
    )


def _restore_tracks(loader: ArtifactLoader, manifest: TrackManifest) -> TrackSet:
    tracks = tuple(
        ObjectTrack(
            track_id=record.track_id,
            track_uid=record.track_uid,
            query_id=record.query_id,
            camera_id=record.camera_id,
            observations=tuple(
                TrackObservation(
                    frame_id=item.frame_id,
                    frame_index=item.frame_index,
                    mask=np.asarray(loader.array(item.raw_mask), dtype=np.bool_),
                    score=1.0 if item.score is None else item.score,
                    bbox_xyxy=item.bbox_xyxy,
                    owned_mask=(
                        None
                        if item.owned_mask is None
                        else np.asarray(loader.array(item.owned_mask), dtype=np.bool_)
                    ),
                )
                for item in record.observations
                if item.raw_mask is not None
            ),
            status=record.status,
            semantic_label=record.semantic_label,
            track_token=record.track_token,
            reason_code=record.reason_code,
        )
        for record in manifest.tracks
    )
    return TrackSet(
        sequence_id=manifest.sequence_id,
        tracks=tracks,
        backend=manifest.backend,
        staged_frames=manifest.staged_frames,
    )


__all__ = ["resume_full_from_foundation"]
