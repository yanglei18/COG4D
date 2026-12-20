"""Per-frame persistence for Object-Aware Scene Decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image, UnidentifiedImageError

from cog4d.config import PipelineConfig
from cog4d.contracts import (
    CompletionCandidate,
    FrameGeometryArtifact,
    FramePartition,
    FrameRecord,
    GeometryFrame,
    ObservationStatus,
    PointCloudArtifact,
    TrackObservationRecord,
    TrackSet,
)
from cog4d.contracts.geometry import Matrix4
from cog4d.contracts.identifiers import validate_path_component
from cog4d.correspondence.depth_support import coherent_depth_support
from cog4d.decomposition.mask_lifting import lift_raw_and_owned_masks
from cog4d.decomposition.mask_ownership import resolve_mask_ownership
from cog4d.decomposition.reference_selection import (
    ReferenceCandidateInput,
    mask_border_statistics,
    silhouette_support,
)
from cog4d.decomposition.scene_partition import build_scene_partition
from cog4d.io import array_artifact, point_cloud_artifact


@dataclass(frozen=True)
class ObservationState:
    track_id: int
    record: TrackObservationRecord
    reference: ReferenceCandidateInput
    completion_candidate: CompletionCandidate
    raw_local: PointCloudArtifact
    raw_world: PointCloudArtifact
    owned_local: PointCloudArtifact
    owned_world: PointCloudArtifact


@dataclass(frozen=True)
class FrameProcessingResult:
    geometry: FrameGeometryArtifact
    partition: FramePartition
    observations: tuple[ObservationState, ...]
    environment_points: np.ndarray[Any, Any]
    environment_colors: np.ndarray[Any, Any]


def _matrix4(value: np.ndarray[Any, Any]) -> Matrix4:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 transform, got {matrix.shape}")
    return cast(
        Matrix4,
        tuple(tuple(float(item) for item in row) for row in matrix),
    )


def _raw_and_owned_masks(
    frame_index: int,
    tracks: TrackSet,
    shape: tuple[int, int],
    *,
    ownership_enabled: bool,
) -> tuple[tuple[Any, ...], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    observations = tuple(
        (track, observation)
        for track in tracks.tracks
        for observation in track.observations
        if observation.frame_index == frame_index
    )
    if not observations:
        empty = np.zeros((0, *shape), dtype=bool)
        return observations, empty, empty
    raw = np.stack([observation.mask for _, observation in observations])
    if not ownership_enabled:
        return observations, raw, raw.copy()
    ownership = resolve_mask_ownership(
        raw,
        track_ids=[track.track_id for track, _ in observations],
        scores=[observation.score for _, observation in observations],
    )
    return observations, ownership.raw_masks, ownership.owned_masks


def _geometry_record(
    *,
    frame: FrameRecord,
    geometry: GeometryFrame,
    valid: np.ndarray[Any, Any],
    config: PipelineConfig,
    output_root: Path,
) -> tuple[FrameGeometryArtifact, str, Any]:
    if geometry.local_coordinate is None:
        raise ValueError(
            f"Geometry frame {frame.frame_id} does not declare local coordinates"
        )
    validate_path_component(frame.frame_id, "frame_id")
    frame_root = f"decomposition/frames/{frame.frame_id}"
    local = array_artifact(
        output_root, f"{frame_root}/local_raw.npy", geometry.pointmap
    )
    world = array_artifact(
        output_root, f"{frame_root}/world_raw.npy", geometry.world_points
    )
    confidence = array_artifact(
        output_root, f"{frame_root}/confidence.npy", geometry.confidence
    )
    validity = array_artifact(output_root, f"{frame_root}/validity.npy", valid)
    raw_confidence = (
        array_artifact(
            output_root,
            f"{frame_root}/confidence_raw.npy",
            geometry.raw_confidence,
        )
        if geometry.raw_confidence is not None
        else None
    )
    shape = geometry.pointmap.shape[:2]
    record = FrameGeometryArtifact(
        frame_id=frame.frame_id,
        frame_index=frame.frame_index,
        local_raw=local,
        world_raw=world,
        confidence_probability=confidence,
        validity_mask=validity,
        t_world_from_camera=_matrix4(geometry.c2w),
        coordinate=geometry.coordinate,
        local_coordinate=geometry.local_coordinate,
        confidence_kind="probability",
        confidence_threshold=config.min_confidence,
        source_resolution=geometry.source_resolution or (frame.width, frame.height),
        processed_resolution=(shape[1], shape[0]),
        confidence_raw=raw_confidence,
    )
    return record, frame_root, local


def _partition_record(
    *,
    frame: FrameRecord,
    frame_root: str,
    partition: Any,
    output_root: Path,
) -> FramePartition:
    masks = {
        "raw": array_artifact(
            output_root,
            f"{frame_root}/raw_foreground_union.npy",
            partition.raw_foreground_union,
        ),
        "owned": array_artifact(
            output_root,
            f"{frame_root}/owned_foreground.npy",
            partition.owned_foreground,
        ),
        "exclusion": array_artifact(
            output_root,
            f"{frame_root}/background_exclusion.npy",
            partition.background_exclusion,
        ),
        "environment": array_artifact(
            output_root,
            f"{frame_root}/unowned_environment.npy",
            partition.unowned_environment,
        ),
        "excluded": array_artifact(
            output_root,
            f"{frame_root}/excluded_or_unknown.npy",
            partition.excluded_or_unknown,
        ),
        "invalid": array_artifact(
            output_root,
            f"{frame_root}/invalid.npy",
            partition.invalid_geometry,
        ),
    }
    counts = partition.counts
    return FramePartition(
        frame_id=frame.frame_id,
        frame_index=frame.frame_index,
        pixel_count=partition.pixel_count,
        owned_foreground_count=counts["owned_foreground"],
        unowned_environment_count=counts["unowned_environment"],
        excluded_or_unknown_count=counts["excluded_or_unknown"],
        invalid_count=counts["invalid"],
        raw_foreground_union=masks["raw"],
        background_exclusion=masks["exclusion"],
        unowned_environment=masks["environment"],
        excluded_or_unknown=masks["excluded"],
        invalid=masks["invalid"],
        owned_foreground=masks["owned"],
    )


def _matching_support(
    geometry: GeometryFrame,
    owned_mask: np.ndarray[Any, Any],
    strict_count: int,
    config: PipelineConfig,
) -> np.ndarray[Any, Any] | None:
    """Save valid owned pixels before the persisted validity mask is thresholded."""
    floor = config.matching_fallback_confidence
    if floor is None:
        return None
    if strict_count >= config.min_support and (
        not config.retry_failed_matching or np.count_nonzero(owned_mask) <= strict_count
    ):
        return None
    support = (
        owned_mask
        & geometry.validity
        & np.isfinite(geometry.pointmap).all(axis=2)
        & (geometry.pointmap[..., 2] > 0)
        & np.isfinite(geometry.world_points).all(axis=2)
        & np.isfinite(geometry.confidence)
        & (geometry.confidence >= floor)
    )
    required = max(config.min_support, strict_count + 1)
    return support if np.count_nonzero(support) >= required else None


def first_background_mask(
    local: np.ndarray[Any, Any],
    world: np.ndarray[Any, Any],
    exclusion: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Select raw background rays independently of the object confidence mask."""
    if (
        local.ndim != 3
        or local.shape[-1] != 3
        or world.shape != local.shape
        or exclusion.shape != local.shape[:2]
        or exclusion.dtype != bool
    ):
        raise ValueError("Expected aligned pointmaps and a boolean exclusion mask")
    return (
        ~exclusion
        & np.isfinite(world).all(axis=-1)
        & np.isfinite(local).all(axis=-1)
        & (local[..., 2] > 0)
    )


def process_frame(
    *,
    frame: FrameRecord,
    geometry: GeometryFrame,
    tracks: TrackSet,
    config: PipelineConfig,
    output_root: Path,
) -> FrameProcessingResult:
    """Persist one frame's geometry, masks, partial clouds, and audit rows."""

    if geometry.local_coordinate is None:
        raise ValueError(
            f"Geometry frame {frame.frame_id} does not declare local coordinates"
        )
    shape = geometry.pointmap.shape[:2]
    observations, raw_masks, owned_masks = _raw_and_owned_masks(
        frame.frame_index,
        tracks,
        shape,
        ownership_enabled=config.ownership_enabled,
    )
    valid = (
        geometry.validity
        & np.isfinite(geometry.world_points).all(axis=2)
        & np.isfinite(geometry.pointmap).all(axis=2)
        & (geometry.confidence >= config.min_confidence)
    )
    partition = build_scene_partition(
        valid,
        raw_masks,
        owned_masks,
        dilation_radius=config.dilation_radius,
    )
    try:
        rgb = np.asarray(Image.open(frame.rgb_path).convert("RGB"), dtype=np.uint8)
    except UnidentifiedImageError:
        if config.geometry_backend != "mock":
            raise
        # Contract tests intentionally use opaque RGB placeholders. Real backends
        # must always provide decodable images; only the deterministic mock may
        # synthesize neutral colors for its generated geometry.
        rgb = np.full((*shape, 3), 127, dtype=np.uint8)
    if rgb.shape[:2] != shape:
        raise ValueError(
            f"RGB/geometry shape mismatch for {frame.frame_id}: "
            f"rgb={rgb.shape[:2]} geometry={shape}"
        )
    geometry_record, frame_root, local_artifact = _geometry_record(
        frame=frame,
        geometry=geometry,
        valid=valid,
        config=config,
        output_root=output_root,
    )
    partition_record = _partition_record(
        frame=frame,
        frame_root=frame_root,
        partition=partition,
        output_root=output_root,
    )
    states: list[ObservationState] = []
    if observations:
        local_clouds = lift_raw_and_owned_masks(
            geometry.pointmap,
            raw_masks,
            owned_masks,
            track_ids=[track.track_id for track, _ in observations],
            confidence=geometry.confidence,
            min_confidence=config.min_confidence,
            validity_mask=geometry.validity,
        )
        world_clouds = lift_raw_and_owned_masks(
            geometry.world_points,
            raw_masks,
            owned_masks,
            track_ids=[track.track_id for track, _ in observations],
            confidence=geometry.confidence,
            min_confidence=config.min_confidence,
            validity_mask=geometry.validity,
            require_positive_depth=False,
        )
        for index, ((track, observation), local_pair, world_pair) in enumerate(
            zip(observations, local_clouds, world_clouds, strict=True)
        ):
            validate_path_component(track.track_uid, "track_uid")
            object_root = f"decomposition/tracks/{track.track_uid}/{frame.frame_id}"
            raw_mask = array_artifact(
                output_root, f"{object_root}/raw_mask.npy", raw_masks[index]
            )
            owned_mask = (
                array_artifact(
                    output_root, f"{object_root}/owned_mask.npy", owned_masks[index]
                )
                if config.ownership_enabled
                else None
            )
            raw_local = point_cloud_artifact(
                output_root,
                f"{object_root}/raw_local.ply",
                local_pair.raw_cloud.points,
                geometry.local_coordinate,
            )
            raw_world = point_cloud_artifact(
                output_root,
                f"{object_root}/raw_world.ply",
                world_pair.raw_cloud.points,
                geometry.coordinate,
            )
            owned_local = point_cloud_artifact(
                output_root,
                f"{object_root}/owned_local.ply",
                local_pair.owned_cloud.points,
                geometry.local_coordinate,
            )
            owned_world = point_cloud_artifact(
                output_root,
                f"{object_root}/owned_world.ply",
                world_pair.owned_cloud.points,
                geometry.coordinate,
            )
            border = mask_border_statistics(observation.mask)
            support = local_pair.raw_cloud.point_count
            # Keep fallback evidence separate from strict partials and ranking.
            extra = _matching_support(geometry, owned_masks[index], support, config)
            retry_only = support >= config.min_support
            # Preserve the original first pass and reference ranking. Only a
            # previously unsupported observation needs a new persisted mask.
            if config.coherent_depth_retry and support == 0 and extra is None:
                extra = coherent_depth_support(
                    owned_masks[index],
                    geometry.pointmap[..., 2],
                    geometry.world_points,
                    geometry.confidence,
                    min_support=config.min_support,
                )
                retry_only = True
            retry_artifact = None
            if extra is not None and retry_only:
                # Full-resolution masks are often identical. Reuse the hashed
                # ownership artifact rather than writing the same pixels twice.
                retry_artifact = (
                    owned_mask
                    if owned_mask is not None
                    and np.array_equal(extra, owned_masks[index])
                    else array_artifact(output_root, f"{object_root}/retry.npy", extra)
                )
            accepted = support > 0 or extra is not None
            record = TrackObservationRecord(
                frame_id=frame.frame_id,
                frame_index=frame.frame_index,
                status=ObservationStatus.ACCEPTED
                if accepted
                else ObservationStatus.REJECTED,
                score=observation.score,
                bbox_xyxy=observation.bbox_xyxy,
                mask_pixel_count=observation.mask_pixel_count,
                valid_point_count=support,
                valid_point_ratio=local_pair.raw_cloud.valid_ratio,
                excluded_region_overlap=0.0,
                touches_border=bool(border.touched_sides),
                raw_mask=raw_mask,
                owned_mask=owned_mask,
                camera_local_partial=raw_local,
                world_partial=raw_world,
                owned_camera_local_partial=owned_local
                if config.ownership_enabled
                else None,
                owned_world_partial=owned_world if config.ownership_enabled else None,
                reason_code=None if accepted else "insufficient_valid_support",
                matching_support=(
                    array_artifact(output_root, f"{object_root}/matching.npy", extra)
                    if extra is not None and not retry_only
                    else None
                ),
                retry_support=retry_artifact,
            )
            reference = ReferenceCandidateInput(
                frame_id=frame.frame_id,
                frame_index=frame.frame_index,
                mask_pixels=observation.mask_pixel_count,
                geometry_valid_support=local_pair.raw_cloud.geometry_valid_pixels,
                confidence_valid_support=support,
                matching_valid_support=(
                    int(np.count_nonzero(extra))
                    if config.reference_fallback
                    and extra is not None
                    and not retry_only
                    else None
                ),
                border_band_ratio=border.border_band_ratio,
                bbox_touched_sides=border.touched_sides,
                silhouette=(
                    silhouette_support(owned_masks[index], geometry.pointmap)
                    if config.reference_policy
                    in {"cog4d_silhouette", "cog4d_silhouette_fallback"}
                    else None
                ),
            )
            candidate = CompletionCandidate(
                frame_id=frame.frame_id,
                frame_index=frame.frame_index,
                rgb_path=frame.rgb_path,
                mask_path=raw_mask.path,
                pointmap_path=local_artifact.path,
                rgb_sha256=frame.sha256,
                mask_sha256=raw_mask.sha256,
                pointmap_sha256=local_artifact.sha256,
            )
            states.append(
                ObservationState(
                    track.track_id,
                    record,
                    reference,
                    candidate,
                    raw_local,
                    raw_world,
                    owned_local,
                    owned_world,
                )
            )
    environment = partition.unowned_environment
    if config.fixed_camera_background:
        if frame.frame_index == 0:
            environment = first_background_mask(
                geometry.pointmap, geometry.world_points, partition.background_exclusion
            )
        else:
            return FrameProcessingResult(
                geometry_record,
                partition_record,
                tuple(states),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint8),
            )
    return FrameProcessingResult(
        geometry_record,
        partition_record,
        tuple(states),
        geometry.world_points[environment],
        rgb[environment],
    )
