"""Compatibility renderer for legacy materialized scene-frame exports."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from cog4d.contracts import SceneExportRecord
from cog4d.visualization.artifacts import VisualizationSource
from cog4d.visualization.drawing import labeled_grid
from cog4d.visualization.models import ImageRecord, SceneFrameRecord
from cog4d.visualization.output import save_image
from cog4d.visualization.ply_stream import (
    PointSegment,
    SampledPointCloud,
    sample_ascii_point_cloud,
)
from cog4d.visualization.spatial import (
    render_colored_points,
    shared_projection_bounds,
)

MAX_POINTS_PER_FRAME = 30_000
MAX_POINTS_GLOBAL = 120_000


@dataclass(frozen=True, slots=True)
class _PreparedFrame:
    record: SceneExportRecord
    sample: SampledPointCloud


def _sample_quotas(count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    base, remainder = divmod(MAX_POINTS_GLOBAL, count)
    return tuple(
        min(MAX_POINTS_PER_FRAME, base + (1 if index < remainder else 0))
        for index in range(count)
    )


def _object_quotas(counts: tuple[int, ...], budget: int) -> tuple[int, ...]:
    quotas = [0] * len(counts)
    remaining = list(counts)
    available = min(max(budget, 0), sum(counts))
    while available:
        active = [index for index, count in enumerate(remaining) if count > 0]
        if not active:
            break
        share = max(1, available // len(active))
        for index in active:
            retained = min(remaining[index], share, available)
            quotas[index] += retained
            remaining[index] -= retained
            available -= retained
            if not available:
                break
    return tuple(quotas)


def _scene_segments(
    environment_count: int,
    object_counts: tuple[int, ...],
    budget: int,
) -> tuple[PointSegment, ...]:
    object_total = sum(object_counts)
    object_budget = min(object_total, (budget + 1) // 2)
    environment_budget = min(environment_count, budget - object_budget)
    unused = budget - object_budget - environment_budget
    if unused:
        additional_objects = min(object_total - object_budget, unused)
        object_budget += additional_objects
        unused -= additional_objects
        environment_budget += min(environment_count - environment_budget, unused)
    return (
        PointSegment(environment_count, environment_budget),
        *(
            PointSegment(count, quota)
            for count, quota in zip(
                object_counts,
                _object_quotas(object_counts, object_budget),
                strict=True,
            )
        ),
    )


def _timeline_indices(count: int, limit: int = 6) -> tuple[int, ...]:
    if count <= limit:
        return tuple(range(count))
    return tuple(int(item) for item in np.unique(np.linspace(0, count - 1, limit)))


def render_materialized_scene_composition(
    source: VisualizationSource,
    output_root: Path,
    *,
    frame_ids: Collection[str] | None = None,
    track_uids: Collection[str] | None = None,
) -> tuple[tuple[ImageRecord, ...], tuple[SceneFrameRecord, ...], tuple[str, ...]]:
    """Render authenticated legacy ``scene_frames/*.ply`` artifacts."""

    if source.full_scene is None or not source.scene_exports:
        return (), (), ()
    selected_frames = set(frame_ids) if frame_ids is not None else None
    selected_tracks = set(track_uids) if track_uids is not None else None
    if selected_tracks is not None and not selected_tracks.intersection(
        track.track_uid for track in source.full_scene.tracks
    ):
        return (), (), ()
    warnings = (
        (
            "scene-composition exports are sequence-level and retain all "
            "grounded tracks"
        ),
    ) if selected_tracks is not None else ()
    selected_records = tuple(
        record
        for record in source.scene_exports
        if selected_frames is None or record.frame_id in selected_frames
    )
    scene_by_id = {item.frame_id: item for item in source.full_scene.frames}
    track_by_id = {item.track_id: item for item in source.full_scene.tracks}
    environment_count = source.full_scene.observed_environment.point_count
    prepared: list[_PreparedFrame] = []
    for record, quota in zip(
        selected_records,
        _sample_quotas(len(selected_records)),
        strict=True,
    ):
        if record.sequence_id != source.sequence.sequence_id:
            raise ValueError("scene export targets a different sequence")
        if record.point_cloud.coordinate != source.full_scene.coordinate:
            raise ValueError("scene export uses a different scene coordinate")
        object_counts = tuple(
            track_by_id[state.track_id].canonical_mesh.vertex_count
            for state in scene_by_id[record.frame_id].objects
        )
        sample = sample_ascii_point_cloud(
            source.loader.path(record.point_cloud),
            expected_point_count=record.point_cloud.point_count,
            max_points=quota,
            segments=_scene_segments(environment_count, object_counts, quota),
        )
        prepared.append(_PreparedFrame(record=record, sample=sample))
    if not prepared:
        return (), (), warnings

    shared_bounds = shared_projection_bounds(
        item.sample.points for item in prepared
    )
    images: list[ImageRecord] = []
    records: list[SceneFrameRecord] = []
    timeline_panels: list[tuple[str, Image.Image]] = []
    timeline_positions = set(_timeline_indices(len(prepared)))
    for position, item in enumerate(prepared):
        record = item.record
        projection = render_colored_points(
            item.sample.points,
            item.sample.colors,
            normalization_bounds=shared_bounds,
            max_points=MAX_POINTS_PER_FRAME,
        )
        object_count = len(scene_by_id[record.frame_id].objects)
        title = (
            f"{record.frame_id}  |  environment + "
            f"{object_count} complete object(s)"
        )
        overview = labeled_grid(
            ((title, projection),),
            panel_width=900,
        )
        images.append(
            save_image(
                output_root,
                f"scene_composition/frames/{record.frame_id}/overview.png",
                overview,
                kind="object_complete_scene_frame",
                frame_id=record.frame_id,
            )
        )
        records.append(
            SceneFrameRecord(
                frame_id=record.frame_id,
                frame_index=record.frame_index,
                point_count=record.point_cloud.point_count,
                point_cloud_sha256=record.point_cloud.sha256,
                representation="materialized",
                source_geometry_sha256s=(record.point_cloud.sha256,),
            )
        )
        if position in timeline_positions:
            timeline_panels.append((f"4D scene: {record.frame_id}", projection))
    images.append(
        save_image(
            output_root,
            "scene_composition/timeline.png",
            labeled_grid(tuple(timeline_panels), panel_width=280),
            kind="object_complete_scene_timeline",
        )
    )
    return tuple(images), tuple(records), warnings
