"""Scene Decomposition visualizations backed by Pi3X and SAM3 artifacts."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from cog4d.contracts import QueryKind
from cog4d.visualization.artifacts import VisualizationSource
from cog4d.visualization.drawing import (
    FOREGROUND_COLOR,
    OBSERVED_ENVIRONMENT_COLOR,
    draw_prompts,
    labeled_grid,
    overlay_masks,
    render_confidence,
    render_partition,
    stable_track_color,
)
from cog4d.visualization.inputs import load_external_rgb
from cog4d.visualization.models import ImageRecord
from cog4d.visualization.output import save_image
from cog4d.visualization.spatial import render_point_groups


def _mask(value: NDArray[np.generic], name: str) -> NDArray[np.bool_]:
    array = np.asarray(value)
    if array.dtype != np.dtype(np.bool_) or array.ndim != 2:
        raise ValueError(f"{name} must be a boolean [H, W] mask")
    return np.asarray(array, dtype=np.bool_)


def _prompt_overlay(
    source: VisualizationSource, frame_index: int, rgb: Image.Image
) -> Image.Image:
    frame_id = source.sequence.frames[frame_index].frame_id
    boxes: list[tuple[float, float, float, float]] = []
    points: list[tuple[float, float, int]] = []
    for query in source.queries.queries:
        if query.seed_frame_id != frame_id:
            continue
        if query.kind is QueryKind.BOX and query.payload.box_xyxy is not None:
            boxes.append(query.payload.box_xyxy)
        if query.kind is QueryKind.POINT:
            points.extend(
                (x, y, label)
                for (x, y), label in zip(
                    query.payload.points_xy,
                    query.payload.point_labels,
                    strict=True,
                )
            )
    return draw_prompts(rgb, boxes=boxes, points=points)


def _track_masks(
    source: VisualizationSource,
    frame_index: int,
    shape: tuple[int, int],
    *,
    track_uids: Collection[str] | None = None,
) -> list[tuple[str, NDArray[np.bool_]]]:
    selected = set(track_uids) if track_uids is not None else None
    result: list[tuple[str, NDArray[np.bool_]]] = []
    for track in source.tracks.tracks:
        if selected is not None and track.track_uid not in selected:
            continue
        observation = next(
            (item for item in track.observations if item.frame_index == frame_index),
            None,
        )
        if observation is None:
            continue
        artifact = observation.owned_mask or observation.raw_mask
        if artifact is None:
            continue
        value = _mask(source.loader.array(artifact), f"track {track.track_uid} mask")
        if value.shape != shape:
            raise ValueError(
                f"track {track.track_uid} mask shape does not match frame {frame_index}"
            )
        result.append((track.track_uid, value))
    return result


def _world_point_groups(
    world: NDArray[np.float64],
    environment: NDArray[np.bool_],
    foreground: NDArray[np.bool_],
    masks: Collection[tuple[str, NDArray[np.bool_]]],
    *,
    include_residual_foreground: bool = True,
) -> list[tuple[NDArray[np.generic], tuple[int, int, int]]]:
    """Group only partition-supported finite candidates for 3D rendering."""

    groups: list[tuple[NDArray[np.generic], tuple[int, int, int]]] = [
        (world[environment], OBSERVED_ENVIRONMENT_COLOR)
    ]
    assigned = np.zeros(foreground.shape, dtype=np.bool_)
    for uid, mask in masks:
        supported = mask & foreground
        groups.append((world[supported], stable_track_color(uid)))
        assigned |= supported
    residual = foreground & ~assigned
    if include_residual_foreground and np.any(residual):
        groups.append((world[residual], FOREGROUND_COLOR))
    return groups


def _point_groups_have_finite_points(
    groups: Collection[tuple[NDArray[np.generic], tuple[int, int, int]]],
) -> bool:
    """Return whether a valid partition contributes any finite 3D point."""

    return any(
        np.isfinite(np.asarray(points).reshape(-1, 3)).all(axis=1).any()
        for points, _ in groups
    )


def render_scene_decomposition(
    source: VisualizationSource,
    output_root: Path,
    *,
    frame_ids: Collection[str] | None = None,
    track_uids: Collection[str] | None = None,
) -> tuple[tuple[ImageRecord, ...], int, tuple[str, ...]]:
    records: list[ImageRecord] = []
    warnings: list[str] = []
    rendered_frames = 0
    geometry_by_index = {item.frame_index: item for item in source.geometry.frames}
    partition_by_index = {
        item.frame_index: item for item in source.decomposition.frames
    }
    selected = set(frame_ids) if frame_ids is not None else None

    for frame in source.sequence.frames:
        if selected is not None and frame.frame_id not in selected:
            continue
        geometry = geometry_by_index[frame.frame_index]
        partition = partition_by_index[frame.frame_index]
        confidence = source.loader.array(geometry.confidence_probability)
        validity = source.loader.array(geometry.validity_mask)
        foreground_artifact = (
            partition.owned_foreground or partition.raw_foreground_union
        )
        foreground = _mask(source.loader.array(foreground_artifact), "owned foreground")
        environment = _mask(
            source.loader.array(partition.unowned_environment),
            "observed environment",
        )
        excluded = _mask(
            source.loader.array(partition.excluded_or_unknown),
            "excluded or unknown",
        )
        invalid = _mask(source.loader.array(partition.invalid), "invalid geometry")
        shape = foreground.shape

        rgb_source = load_external_rgb(source, frame.frame_index)
        prompted_source = _prompt_overlay(source, frame.frame_index, rgb_source)
        rgb = rgb_source.resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
        prompted = prompted_source.resize(
            (shape[1], shape[0]), Image.Resampling.BILINEAR
        )
        masks = _track_masks(
            source,
            frame.frame_index,
            shape,
            track_uids=track_uids,
        )
        track_overlay = overlay_masks(
            rgb,
            [(mask, stable_track_color(uid)) for uid, mask in masks],
        )
        if not masks and track_uids is None:
            track_overlay = overlay_masks(rgb, [(foreground, FOREGROUND_COLOR)])
        confidence_image = Image.fromarray(
            render_confidence(confidence, validity),
            mode="RGB",
        )
        partition_image = Image.fromarray(
            render_partition(foreground, environment, excluded, invalid),
            mode="RGB",
        )
        overview = labeled_grid(
            (
                ("Input / prompts", prompted),
                ("SAM3 tracked objects (ownership-resolved)", track_overlay),
                ("Pi3X confidence", confidence_image),
                ("Partition: FG / environment / excluded / invalid", partition_image),
            )
        )
        base = f"scene_decomposition/frames/{frame.frame_id}"
        records.append(
            save_image(
                output_root,
                f"{base}/overview.png",
                overview,
                kind="scene_decomposition_overview",
                frame_id=frame.frame_id,
            )
        )

        world = np.asarray(source.loader.array(geometry.world_raw), dtype=np.float64)
        if world.shape != (*shape, 3):
            raise ValueError(
                f"world pointmap shape mismatch for frame {frame.frame_id}"
            )
        groups = _world_point_groups(
            world,
            environment,
            foreground,
            masks,
            include_residual_foreground=track_uids is None,
        )
        if not _point_groups_have_finite_points(groups):
            warnings.append(
                f"frame {frame.frame_id} has no valid 3D points; "
                "wrote a diagnostic placeholder"
            )
        world_image = render_point_groups(groups)
        world_panel = labeled_grid(
            (("Pi3X world partition: environment + tracked objects", world_image),),
            panel_width=900,
        )
        records.append(
            save_image(
                output_root,
                f"{base}/world_partition.png",
                world_panel,
                kind="scene_decomposition_world",
                frame_id=frame.frame_id,
            )
        )
        rendered_frames += 1
    return tuple(records), rendered_frames, tuple(warnings)
