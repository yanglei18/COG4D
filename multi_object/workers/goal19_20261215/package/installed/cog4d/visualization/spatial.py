"""Deterministic fixed-view projections for 3D debug artifacts."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from cog4d.contracts import SimilarityTransform

Color = tuple[int, int, int]
CANONICAL_COLOR: Color = (236, 126, 37)
SCENE_COLOR: Color = (31, 157, 214)


@dataclass(frozen=True, slots=True)
class ProjectionBounds:
    """Fixed projected percentile bounds shared by a temporal visualization."""

    low: tuple[float, float]
    high: tuple[float, float]


def _empty_geometry_image(*, width: int, height: int) -> Image.Image:
    """Return a deterministic diagnostic for a valid empty geometry view."""

    image = Image.new("RGB", (width, height), (248, 249, 251))
    draw = ImageDraw.Draw(image)
    text = "No valid 3D points"
    bounds = draw.textbbox((0, 0), text, font=ImageFont.load_default())
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    draw.text(
        ((width - text_width) // 2, (height - text_height) // 2),
        text,
        fill=(91, 99, 111),
        font=ImageFont.load_default(),
    )
    return image


def _deterministic_indices(count: int, limit: int) -> NDArray[np.int64]:
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.unique(np.linspace(0, count - 1, limit, dtype=np.int64))


def _project(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    matrix = np.asarray(
        ((0.866, 0.0, -0.866), (-0.5, -1.0, -0.5)),
        dtype=np.float64,
    )
    return (
        points @ matrix.T,
        points @ np.asarray((0.5, -0.25, 0.5), dtype=np.float64),
    )


def _canvas_coordinates(
    projected: NDArray[np.float64],
    *,
    width: int,
    height: int,
    bounds: ProjectionBounds | None = None,
) -> NDArray[np.int64]:
    if bounds is None:
        low = np.percentile(projected, 1.0, axis=0)
        high = np.percentile(projected, 99.0, axis=0)
    else:
        low = np.asarray(bounds.low, dtype=np.float64)
        high = np.asarray(bounds.high, dtype=np.float64)
    normalized = np.clip((projected - low) / np.maximum(high - low, 1e-9), 0.0, 1.0)
    result = np.empty_like(normalized, dtype=np.int64)
    result[:, 0] = np.rint(24 + normalized[:, 0] * (width - 48)).astype(np.int64)
    result[:, 1] = np.rint(24 + (1.0 - normalized[:, 1]) * (height - 48)).astype(
        np.int64
    )
    return result


def _rasterize_colored_squares(
    coordinates: NDArray[np.int64],
    colors: NDArray[np.uint8],
    depth: NDArray[np.float64],
    *,
    width: int,
    height: int,
) -> Image.Image:
    """Rasterize the legacy inclusive 2x2 point squares without Python loops."""

    order = np.argsort(depth, kind="stable")
    sorted_xy = coordinates[order]
    sorted_colors = colors[order]
    offsets = np.asarray(
        ((0, 0), (1, 0), (0, 1), (1, 1)),
        dtype=np.int64,
    )
    pixels = (sorted_xy[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
    pixel_colors = np.repeat(sorted_colors, len(offsets), axis=0)
    valid = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    pixels = pixels[valid]
    pixel_colors = pixel_colors[valid]
    linear = pixels[:, 1] * width + pixels[:, 0]

    # PIL's loop draws points from far to near, so the last write to each
    # pixel wins. Select those same writes explicitly for duplicate indices.
    _, reverse_first = np.unique(linear[::-1], return_index=True)
    retained = len(linear) - 1 - reverse_first
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas.reshape(-1, 3)[linear[retained]] = pixel_colors[retained]
    return Image.fromarray(canvas)


def projection_bounds(raw_points: NDArray[np.generic]) -> ProjectionBounds:
    """Compute robust fixed-view bounds once from a bounded global sample."""

    points = np.asarray(raw_points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError("projection bounds require finite points")
    projected = _project(points)[0]
    low = np.percentile(projected, 1.0, axis=0)
    high = np.percentile(projected, 99.0, axis=0)
    return ProjectionBounds(
        low=(float(low[0]), float(low[1])),
        high=(float(high[0]), float(high[1])),
    )


def shared_projection_bounds(
    point_sets: Iterable[NDArray[np.generic]],
) -> ProjectionBounds:
    """Merge robust per-frame bounds while retaining no temporal point arrays."""

    low = np.full((2,), np.inf, dtype=np.float64)
    high = np.full((2,), -np.inf, dtype=np.float64)
    found = False
    for points in point_sets:
        value = np.asarray(points).reshape(-1, 3)
        if not len(value):
            continue
        bounds = projection_bounds(value)
        low = np.minimum(low, np.asarray(bounds.low, dtype=np.float64))
        high = np.maximum(high, np.asarray(bounds.high, dtype=np.float64))
        found = True
    if not found:
        raise ValueError("shared projection bounds require finite points")
    return ProjectionBounds(
        low=(float(low[0]), float(low[1])),
        high=(float(high[0]), float(high[1])),
    )


def _confidence_color(confidence: float) -> Color:
    value = float(np.clip(confidence, 0.0, 1.0))
    start = np.asarray((224, 68, 80), dtype=np.float32)
    end = np.asarray((24, 181, 166), dtype=np.float32)
    color = np.rint(start * (1.0 - value) + end * value)
    return int(color[0]), int(color[1]), int(color[2])


def render_point_groups(
    groups: Sequence[tuple[NDArray[np.generic], Color]],
    *,
    width: int = 900,
    height: int = 560,
    max_points: int = 30000,
) -> Image.Image:
    prepared: list[tuple[NDArray[np.float64], Color]] = []
    for raw_points, color in groups:
        points = np.asarray(raw_points, dtype=np.float64).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        limit = max(1, max_points // max(len(groups), 1))
        indices = _deterministic_indices(len(points), limit)
        if len(indices):
            prepared.append((points[indices], color))
    if not prepared:
        return _empty_geometry_image(width=width, height=height)
    all_points = np.concatenate([item[0] for item in prepared], axis=0)
    projected, depth = _project(all_points)
    coordinates = _canvas_coordinates(projected, width=width, height=height)
    colors = np.concatenate(
        [
            np.tile(np.asarray(color, dtype=np.uint8), (len(points), 1))
            for points, color in prepared
        ],
        axis=0,
    )
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for index in np.argsort(depth, kind="stable"):
        x, y = coordinates[index]
        point_color: Color = (
            int(colors[index, 0]),
            int(colors[index, 1]),
            int(colors[index, 2]),
        )
        draw.rectangle(
            (int(x), int(y), int(x) + 1, int(y) + 1),
            fill=point_color,
        )
    return image


def render_colored_points(
    raw_points: NDArray[np.generic],
    raw_colors: NDArray[np.generic] | None,
    *,
    normalization_points: NDArray[np.generic] | None = None,
    normalization_bounds: ProjectionBounds | None = None,
    width: int = 900,
    height: int = 560,
    max_points: int = 30000,
) -> Image.Image:
    """Project a colored point cloud with optional shared sequence bounds."""

    points = np.asarray(raw_points, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if raw_colors is None:
        colors = np.full((len(finite), 3), 170, dtype=np.uint8)[finite]
    else:
        color_values = np.asarray(raw_colors)
        if color_values.shape != (len(finite), 3):
            raise ValueError("point colors must have shape [N, 3]")
        colors = np.asarray(np.clip(color_values, 0, 255), dtype=np.uint8)[finite]
    if not len(points):
        return _empty_geometry_image(width=width, height=height)
    selected = _deterministic_indices(len(points), max_points)
    points, colors = points[selected], colors[selected]
    projected, depth = _project(points)

    if normalization_points is not None and normalization_bounds is not None:
        raise ValueError(
            "provide normalization_points or normalization_bounds, not both"
        )
    if normalization_bounds is not None:
        low = np.asarray(normalization_bounds.low, dtype=np.float64)
        high = np.asarray(normalization_bounds.high, dtype=np.float64)
    elif normalization_points is not None:
        normalization = np.asarray(
            normalization_points,
            dtype=np.float64,
        ).reshape(-1, 3)
        normalization = normalization[np.isfinite(normalization).all(axis=1)]
        if not len(normalization):
            raise ValueError("normalization points contain no finite values")
        bounds_source = _project(normalization)[0]
        low = np.percentile(bounds_source, 1.0, axis=0)
        high = np.percentile(bounds_source, 99.0, axis=0)
    else:
        low = np.percentile(projected, 1.0, axis=0)
        high = np.percentile(projected, 99.0, axis=0)
    normalized = np.clip(
        (projected - low) / np.maximum(high - low, 1e-9),
        0.0,
        1.0,
    )
    coordinates = np.empty_like(normalized, dtype=np.int64)
    coordinates[:, 0] = np.rint(24 + normalized[:, 0] * (width - 48)).astype(np.int64)
    coordinates[:, 1] = np.rint(24 + (1.0 - normalized[:, 1]) * (height - 48)).astype(
        np.int64
    )

    return _rasterize_colored_squares(
        coordinates,
        colors,
        depth,
        width=width,
        height=height,
    )


def transform_canonical(
    points: NDArray[np.generic],
    transform: SimilarityTransform,
) -> NDArray[np.float64]:
    value = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rotation = np.asarray(transform.rotation, dtype=np.float64)
    translation = np.asarray(transform.translation, dtype=np.float64)
    return transform.scale * (value @ rotation.T) + translation


def render_lifted_pairs(
    canonical_in_scene: NDArray[np.generic],
    scene_points: NDArray[np.generic],
    weights: NDArray[np.generic],
    *,
    width: int = 760,
    height: int = 520,
    max_pairs: int = 200,
) -> Image.Image:
    canonical = np.asarray(canonical_in_scene, dtype=np.float64).reshape(-1, 3)
    scene = np.asarray(scene_points, dtype=np.float64).reshape(-1, 3)
    confidence = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(canonical) != len(scene) or len(scene) != len(confidence) or not len(scene):
        raise ValueError("lifted pair arrays must have equal non-zero length")
    finite = (
        np.isfinite(canonical).all(axis=1)
        & np.isfinite(scene).all(axis=1)
        & np.isfinite(confidence)
    )
    canonical, scene, confidence = canonical[finite], scene[finite], confidence[finite]
    if not len(scene):
        raise ValueError("lifted pairs contain no finite values")
    if np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError("lifted-pair confidence must lie in [0, 1]")
    selected = np.argsort(-confidence, kind="stable")[:max_pairs]
    canonical, scene, confidence = (
        canonical[selected],
        scene[selected],
        confidence[selected],
    )
    coordinates = _canvas_coordinates(
        _project(np.concatenate((canonical, scene), axis=0))[0],
        width=width,
        height=height,
    )
    canonical_xy, scene_xy = np.split(coordinates, 2)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for index, (left, right) in enumerate(zip(canonical_xy, scene_xy, strict=True)):
        color = _confidence_color(float(confidence[index]))
        draw.line((*left, *right), fill=color, width=1)
        draw.ellipse(
            (left[0] - 2, left[1] - 2, left[0] + 2, left[1] + 2),
            fill=CANONICAL_COLOR,
        )
        draw.ellipse(
            (right[0] - 2, right[1] - 2, right[0] + 2, right[1] + 2),
            fill=SCENE_COLOR,
        )
    draw.text(
        (10, 8),
        "orange: canonical   blue: Pi3X scene   confidence: red=0, teal=1",
        fill=(35, 42, 52),
        font=ImageFont.load_default(),
    )
    return image
