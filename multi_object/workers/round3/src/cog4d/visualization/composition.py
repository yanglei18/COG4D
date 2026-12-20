"""Fixed-view projections of layered or materialized complete 4D scenes."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from cog4d.contracts import GroundedTrack, SceneFrame
from cog4d.io.artifacts import canonical_json_hash
from cog4d.visualization.artifacts import VisualizationSource
from cog4d.visualization.drawing import labeled_grid
from cog4d.visualization.materialized_composition import (
    MAX_POINTS_GLOBAL as MAX_POINTS_GLOBAL,
)
from cog4d.visualization.materialized_composition import (
    _sample_quotas as _sample_quotas,
)
from cog4d.visualization.materialized_composition import (
    render_materialized_scene_composition,
)
from cog4d.visualization.models import ImageRecord, SceneFrameRecord
from cog4d.visualization.output import save_image
from cog4d.visualization.ply_stream import (
    PointSegment,
    SampledPointCloud,
    sample_ascii_point_cloud,
)
from cog4d.visualization.spatial import (
    ProjectionBounds,
    render_colored_points,
    shared_projection_bounds,
)

MAX_POINTS_PER_FRAME = 30_000


@dataclass(frozen=True, slots=True)
class _PreparedLayeredFrame:
    frame: SceneFrame
    points: np.ndarray
    colors: np.ndarray
    full_point_count: int
    virtual_sha256: str
    source_geometry_sha256s: tuple[str, ...]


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
    *,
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


def _colors_or_default(
    sample: SampledPointCloud,
    color: tuple[int, int, int],
) -> np.ndarray:
    if sample.colors is not None:
        return sample.colors
    return np.tile(np.asarray(color, dtype=np.uint8), (len(sample.points), 1))


def _track_color(track_id: int) -> tuple[int, int, int]:
    palette = (
        (45, 175, 210),
        (236, 142, 48),
        (125, 190, 95),
        (184, 105, 196),
    )
    return palette[track_id % len(palette)]


def _virtual_frame_sha256(
    source: VisualizationSource,
    frame: SceneFrame,
    source_geometry_sha256s: tuple[str, ...],
    rendered_track_ids: frozenset[int],
) -> str:
    scene = source.full_scene
    if scene is None:
        raise ValueError("layered scene manifest is unavailable")
    return canonical_json_hash(
        {
            "representation": "layered",
            "sequence_id": scene.sequence_id,
            "frame": {
                "frame_id": frame.frame_id,
                "frame_index": frame.frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "objects": [
                    state.to_dict()
                    for state in frame.objects
                    if state.track_id in rendered_track_ids
                ],
            },
            "source_geometry_sha256s": list(source_geometry_sha256s),
        }
    )


def _prepare_layered_frame(
    source: VisualizationSource,
    frame: SceneFrame,
    environment: SampledPointCloud,
    environment_colors: np.ndarray,
    object_samples: dict[int, SampledPointCloud],
    track_by_id: dict[int, GroundedTrack],
) -> _PreparedLayeredFrame:
    scene = source.full_scene
    if scene is None:
        raise ValueError("layered scene manifest is unavailable")
    point_parts: list[np.ndarray] = [environment.points]
    color_parts: list[np.ndarray] = [environment_colors]
    full_point_count = scene.observed_environment.point_count
    source_digests: list[str] = [scene.observed_environment.sha256]
    for state in frame.objects:
        if state.track_id not in object_samples:
            continue
        track = track_by_id[state.track_id]
        sample = object_samples[state.track_id]
        rotation = np.asarray(state.pose.rotation, dtype=np.float64)
        translation = np.asarray(state.pose.translation, dtype=np.float64)
        transformed = np.asarray(
            state.effective_scale * (sample.points @ rotation.T) + translation,
            dtype=np.float32,
        )
        if not np.isfinite(transformed).all():
            raise ValueError(
                f"non-finite layered object transform for {state.track_uid}"
            )
        point_parts.append(transformed)
        color_parts.append(_colors_or_default(sample, _track_color(state.track_id)))
        full_point_count += track.canonical_mesh.vertex_count
        source_digests.append(track.canonical_mesh.artifact.sha256)
    digests = tuple(source_digests)
    return _PreparedLayeredFrame(
        frame=frame,
        points=np.concatenate(point_parts, axis=0),
        colors=np.concatenate(color_parts, axis=0),
        full_point_count=full_point_count,
        virtual_sha256=_virtual_frame_sha256(
            source,
            frame,
            digests,
            frozenset(object_samples),
        ),
        source_geometry_sha256s=digests,
    )


def _shared_layered_bounds(
    source: VisualizationSource,
    frames: tuple[SceneFrame, ...],
    environment: SampledPointCloud,
    environment_colors: np.ndarray,
    object_samples: dict[int, SampledPointCloud],
    track_by_id: dict[int, GroundedTrack],
) -> ProjectionBounds:
    """Accumulate robust frame bounds without retaining temporal point arrays."""

    return shared_projection_bounds(
        _prepare_layered_frame(
            source,
            frame,
            environment,
            environment_colors,
            object_samples,
            track_by_id,
        ).points
        for frame in frames
    )


def _render_layered_scene_composition(
    source: VisualizationSource,
    output_root: Path,
    *,
    frame_ids: Collection[str] | None,
    track_uids: Collection[str] | None,
) -> tuple[tuple[ImageRecord, ...], tuple[SceneFrameRecord, ...], tuple[str, ...]]:
    """Render background + canonical objects directly from the layered state."""

    scene = source.full_scene
    if scene is None:
        return (), (), ()
    selected_frame_ids = set(frame_ids) if frame_ids is not None else None
    selected_track_uids = set(track_uids) if track_uids is not None else None
    track_by_id = {track.track_id: track for track in scene.tracks}
    if selected_track_uids is not None and not selected_track_uids.intersection(
        track.track_uid for track in scene.tracks
    ):
        return (), (), ()
    selected_frames = tuple(
        frame
        for frame in scene.frames
        if selected_frame_ids is None or frame.frame_id in selected_frame_ids
    )
    if not selected_frames:
        return (), (), ()

    active_track_ids = tuple(
        sorted(
            {
                state.track_id
                for frame in selected_frames
                for state in frame.objects
                if selected_track_uids is None or state.track_uid in selected_track_uids
            }
        )
    )
    object_counts = tuple(
        track_by_id[track_id].canonical_mesh.vertex_count
        for track_id in active_track_ids
    )
    segments = _scene_segments(
        environment_count=scene.observed_environment.point_count,
        object_counts=object_counts,
        budget=MAX_POINTS_PER_FRAME,
    )
    environment = sample_ascii_point_cloud(
        source.loader.path(scene.observed_environment),
        expected_point_count=scene.observed_environment.point_count,
        max_points=segments[0].max_points,
    )
    environment_colors = _colors_or_default(environment, (170, 170, 170))
    object_samples: dict[int, SampledPointCloud] = {}
    for track_id, segment in zip(active_track_ids, segments[1:], strict=True):
        track = track_by_id[track_id]
        object_samples[track_id] = sample_ascii_point_cloud(
            source.loader.path(track.canonical_mesh.artifact),
            expected_point_count=track.canonical_mesh.vertex_count,
            max_points=segment.max_points,
        )

    shared_bounds = _shared_layered_bounds(
        source,
        selected_frames,
        environment,
        environment_colors,
        object_samples,
        track_by_id,
    )

    images: list[ImageRecord] = []
    records: list[SceneFrameRecord] = []
    timeline_panels: list[tuple[str, Image.Image]] = []
    timeline_positions = set(_timeline_indices(len(selected_frames)))
    for position, frame in enumerate(selected_frames):
        item = _prepare_layered_frame(
            source,
            frame,
            environment,
            environment_colors,
            object_samples,
            track_by_id,
        )
        frame = item.frame
        projection = render_colored_points(
            item.points,
            item.colors,
            normalization_bounds=shared_bounds,
            max_points=MAX_POINTS_PER_FRAME,
        )
        object_count = sum(state.track_id in object_samples for state in frame.objects)
        overview = labeled_grid(
            (
                (
                    f"{frame.frame_id}  |  environment + "
                    f"{object_count} complete object(s)",
                    projection,
                ),
            ),
            panel_width=900,
        )
        images.append(
            save_image(
                output_root,
                f"scene_composition/frames/{frame.frame_id}/overview.png",
                overview,
                kind="object_complete_scene_frame",
                frame_id=frame.frame_id,
            )
        )
        records.append(
            SceneFrameRecord(
                frame_id=frame.frame_id,
                frame_index=frame.frame_index,
                point_count=item.full_point_count,
                point_cloud_sha256=item.virtual_sha256,
                representation="layered",
                source_geometry_sha256s=item.source_geometry_sha256s,
            )
        )
        if position in timeline_positions:
            timeline_panels.append((f"4D scene: {frame.frame_id}", projection))
    images.append(
        save_image(
            output_root,
            "scene_composition/timeline.png",
            labeled_grid(tuple(timeline_panels), panel_width=280),
            kind="object_complete_scene_timeline",
        )
    )
    return tuple(images), tuple(records), ()


def render_scene_composition(
    source: VisualizationSource,
    output_root: Path,
    *,
    frame_ids: Collection[str] | None = None,
    track_uids: Collection[str] | None = None,
) -> tuple[tuple[ImageRecord, ...], tuple[SceneFrameRecord, ...], tuple[str, ...]]:
    """Render scene states, preferring persisted exports for legacy runs."""

    if source.full_scene is None:
        return (), (), ()
    if source.scene_exports:
        return render_materialized_scene_composition(
            source,
            output_root,
            frame_ids=frame_ids,
            track_uids=track_uids,
        )
    return _render_layered_scene_composition(
        source,
        output_root,
        frame_ids=frame_ids,
        track_uids=track_uids,
    )
