"""Dependency-light object-centric candidate renderer with point-index buffers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.pixels import (
    CropPolicy,
    PaddingPolicy,
    PixelCenterConvention,
    PixelGridMetadata,
    PixelIndexConvention,
    ResizeCoordinateConvention,
    ResizePolicy,
)
from cog4d.correspondence.models import CandidateRender, CoarsePlacement
from cog4d.full_config import RenderingConfig
from cog4d.grounding.geometry import rotation_exp

_EPSILON = 1e-8


class CandidateVisibilityError(ValueError):
    """No rendered candidate has enough visible support for one observation."""


@dataclass(frozen=True, slots=True)
class _YawCandidate:
    candidate_index: int
    yaw_degrees: float
    rotation: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _PreparedCandidate:
    candidate_index: int
    yaw_degrees: float
    scale: float
    rotation: NDArray[np.float64]
    scaled_rotated_points: NDArray[np.float64]
    scaled_rotated_center: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CandidateRenderer:
    """Track-scoped renderer that reuses canonical samples and yaw transforms."""

    canonical_points: NDArray[np.float64]
    sample_colors: NDArray[np.uint8]
    config: RenderingConfig
    base_placement: CoarsePlacement | None = None
    up_axis_index: int = 1
    canonical_center: NDArray[np.float64] = field(init=False, repr=False)
    yaw_candidates: tuple[_YawCandidate, ...] = field(init=False, repr=False)
    base_candidates: tuple[_PreparedCandidate, ...] = field(init=False, repr=False)

    @classmethod
    def from_mesh(
        cls,
        *,
        vertices: NDArray[np.floating],
        faces: NDArray[np.integer],
        colors: NDArray[np.generic] | None,
        config: RenderingConfig,
        base_placement: CoarsePlacement | None = None,
        up_axis_index: int = 1,
    ) -> CandidateRenderer:
        canonical, sample_colors = _surface_samples(
            vertices,
            faces,
            colors,
            max_samples=config.max_surface_samples,
        )
        return cls(
            canonical_points=canonical,
            sample_colors=sample_colors,
            config=config,
            base_placement=base_placement,
            up_axis_index=up_axis_index,
        )

    def __post_init__(self) -> None:
        canonical = np.asarray(self.canonical_points, dtype=np.float64).copy()
        sample_colors = np.asarray(self.sample_colors, dtype=np.uint8).copy()
        if canonical.ndim != 2 or canonical.shape[1] != 3 or len(canonical) < 3:
            raise ValueError("canonical render points must have shape [N, 3]")
        if sample_colors.shape != canonical.shape:
            raise ValueError("render colors must have one RGB row per canonical point")
        if not np.isfinite(canonical).all():
            raise ValueError("canonical render points must be finite")
        if self.up_axis_index not in {0, 1, 2}:
            raise ValueError("up_axis_index must be 0, 1, or 2")
        canonical.setflags(write=False)
        sample_colors.setflags(write=False)
        center = np.median(canonical, axis=0)
        center.setflags(write=False)
        object.__setattr__(self, "canonical_points", canonical)
        object.__setattr__(self, "sample_colors", sample_colors)
        object.__setattr__(self, "canonical_center", center)

        yaw_candidates: list[_YawCandidate] = []
        for candidate_index, yaw_degrees in enumerate(
            self.config.candidate_yaw_degrees
        ):
            rotation_vector = np.zeros(3, dtype=np.float64)
            rotation_vector[self.up_axis_index] = np.deg2rad(yaw_degrees)
            yaw_rotation = rotation_exp(rotation_vector)
            yaw_rotation.setflags(write=False)
            yaw_candidates.append(
                _YawCandidate(
                    candidate_index=candidate_index,
                    yaw_degrees=yaw_degrees,
                    rotation=yaw_rotation,
                )
            )
        object.__setattr__(self, "yaw_candidates", tuple(yaw_candidates))
        object.__setattr__(
            self,
            "base_candidates",
            (
                ()
                if self.base_placement is None
                else self._prepare_candidates(
                    scale=self.base_placement.scale,
                    initial_rotation=self.base_placement.rotation,
                )
            ),
        )

    def render(
        self,
        *,
        scene_partial: NDArray[np.floating],
        source_mask: NDArray[np.bool_],
        projection: NDArray[np.floating],
        initial_placement: CoarsePlacement | None = None,
    ) -> tuple[CandidateRender, ...]:
        """Render one observation while preserving candidate ordering."""

        partial = np.asarray(scene_partial, dtype=np.float64).reshape(-1, 3)
        if len(partial) < 3 or not np.isfinite(partial).all():
            raise ValueError(
                "coarse placement requires at least three finite scene points"
            )
        mask = np.asarray(source_mask, dtype=np.bool_)
        if mask.ndim != 2 or not np.any(mask):
            raise ValueError("candidate rendering requires a non-empty source mask")
        projection_array = np.asarray(projection, dtype=np.float64)
        if projection_array.shape != (3, 4):
            raise ValueError("projection must have shape [3, 4]")
        crop_box = _expanded_mask_box(mask, expansion=0.18)
        pixel_grid = _crop_grid(
            source_width=mask.shape[1],
            source_height=mask.shape[0],
            crop_box=crop_box,
        )
        if initial_placement is None:
            scale = _coarse_scale(self.canonical_points, partial)
            initial_rotation = np.eye(3, dtype=np.float64)
            pivot_world = np.median(partial, axis=0)
        else:
            scale = initial_placement.scale
            initial_rotation = initial_placement.rotation
            pivot_world = (
                scale * (initial_rotation @ self.canonical_center)
                + initial_placement.translation
            )
        candidates = (
            self.base_candidates
            if self._matches_base(scale, initial_rotation)
            else self._prepare_candidates(
                scale=scale,
                initial_rotation=initial_rotation,
            )
        )
        worker_count = min(self.config.candidate_render_workers, len(candidates))
        if worker_count == 1:
            rendered = tuple(
                self._render_candidate(
                    candidate,
                    pivot_world=pivot_world,
                    projection=projection_array,
                    mask_shape=mask.shape,
                    crop_box=crop_box,
                    pixel_grid=pixel_grid,
                )
                for candidate in candidates
            )
        else:
            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="cog4d-candidate-render",
            ) as executor:
                futures = tuple(
                    executor.submit(
                        self._render_candidate,
                        candidate,
                        pivot_world=pivot_world,
                        projection=projection_array,
                        mask_shape=mask.shape,
                        crop_box=crop_box,
                        pixel_grid=pixel_grid,
                    )
                    for candidate in candidates
                )
                rendered = tuple(future.result() for future in futures)
        result = tuple(candidate for candidate in rendered if candidate is not None)
        if not result:
            raise CandidateVisibilityError(
                "no candidate render has sufficient visible support"
            )
        return result

    def _matches_base(
        self,
        scale: float,
        initial_rotation: NDArray[np.float64],
    ) -> bool:
        base = self.base_placement
        return (
            base is not None
            and scale == base.scale
            and np.array_equal(initial_rotation, base.rotation)
        )

    def _prepare_candidates(
        self,
        *,
        scale: float,
        initial_rotation: NDArray[np.float64],
    ) -> tuple[_PreparedCandidate, ...]:
        prepared: list[_PreparedCandidate] = []
        for yaw in self.yaw_candidates:
            rotation = initial_rotation @ yaw.rotation
            scaled_points = scale * (self.canonical_points @ rotation.T)
            scaled_center = scale * (rotation @ self.canonical_center)
            rotation.setflags(write=False)
            scaled_points.setflags(write=False)
            scaled_center.setflags(write=False)
            prepared.append(
                _PreparedCandidate(
                    candidate_index=yaw.candidate_index,
                    yaw_degrees=yaw.yaw_degrees,
                    scale=scale,
                    rotation=rotation,
                    scaled_rotated_points=scaled_points,
                    scaled_rotated_center=scaled_center,
                )
            )
        return tuple(prepared)

    def _render_candidate(
        self,
        candidate: _PreparedCandidate,
        *,
        pivot_world: NDArray[np.float64],
        projection: NDArray[np.float64],
        mask_shape: tuple[int, ...],
        crop_box: tuple[int, int, int, int],
        pixel_grid: PixelGridMetadata,
    ) -> CandidateRender | None:
        translation = pivot_world - candidate.scaled_rotated_center
        world = candidate.scaled_rotated_points + translation
        image, point_index = _render_points(
            world,
            self.sample_colors,
            projection,
            width=mask_shape[1],
            height=mask_shape[0],
            splat_radius=1,
            crop_box=crop_box,
            chunk_size=self.config.render_chunk_size,
        )
        validity = point_index >= 0
        if int(np.count_nonzero(validity)) < self.config.min_visible_points:
            return None
        return CandidateRender(
            candidate_index=candidate.candidate_index,
            yaw_degrees=candidate.yaw_degrees,
            image=image,
            validity=validity,
            point_index=point_index,
            canonical_points=self.canonical_points,
            pixel_grid=pixel_grid,
            placement=CoarsePlacement(
                scale=candidate.scale,
                rotation=candidate.rotation,
                translation=translation,
            ),
        )


def estimate_projection_dlt(
    world_pointmap: NDArray[np.floating],
    validity: NDArray[np.bool_],
    *,
    max_points: int = 30_000,
) -> NDArray[np.float64]:
    """Estimate a projective world-to-image map from a registered pointmap."""

    pointmap = np.asarray(world_pointmap, dtype=np.float64)
    valid = np.asarray(validity, dtype=np.bool_)
    if pointmap.ndim != 3 or pointmap.shape[2] != 3:
        raise ValueError("world_pointmap must have shape [H, W, 3]")
    if valid.shape != pointmap.shape[:2]:
        raise ValueError("projection validity must match pointmap shape")
    valid &= np.isfinite(pointmap).all(axis=2)
    rows, columns = np.where(valid)
    if len(rows) < 6:
        raise ValueError("projection estimation requires at least six valid points")
    if max_points > 0 and len(rows) > max_points:
        step = max(1, int(np.ceil(len(rows) / max_points)))
        rows = rows[::step][:max_points]
        columns = columns[::step][:max_points]
    world = pointmap[rows, columns]
    homogeneous = np.concatenate(
        [world, np.ones((len(world), 1), dtype=np.float64)], axis=1
    )
    u_values = columns.astype(np.float64)
    v_values = rows.astype(np.float64)
    system = np.zeros((2 * len(world), 12), dtype=np.float64)
    system[0::2, 0:4] = homogeneous
    system[0::2, 8:12] = -u_values[:, None] * homogeneous
    system[1::2, 4:8] = homogeneous
    system[1::2, 8:12] = -v_values[:, None] * homogeneous
    _, _, right_transpose = np.linalg.svd(system, full_matrices=False)
    projection = right_transpose[-1].reshape(3, 4)
    norm = float(np.linalg.norm(projection))
    if norm <= _EPSILON:
        raise ValueError("projection estimation returned a degenerate matrix")
    return np.asarray(projection / norm, dtype=np.float64)


def build_candidate_renders(
    *,
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    colors: NDArray[np.generic] | None,
    scene_partial: NDArray[np.floating],
    source_mask: NDArray[np.bool_],
    projection: NDArray[np.floating],
    config: RenderingConfig,
    initial_placement: CoarsePlacement | None = None,
    up_axis_index: int = 1,
) -> tuple[CandidateRender, ...]:
    """Render one observation through the reusable track-scoped implementation."""

    renderer = CandidateRenderer.from_mesh(
        vertices=vertices,
        faces=faces,
        colors=colors,
        config=config,
        base_placement=initial_placement,
        up_axis_index=up_axis_index,
    )
    return renderer.render(
        scene_partial=scene_partial,
        source_mask=source_mask,
        projection=projection,
        initial_placement=initial_placement,
    )


def _surface_samples(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    colors: NDArray[np.generic] | None,
    *,
    max_samples: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("vertices must have shape [N, 3]")
    if triangles.size and (
        int(np.min(triangles)) < 0 or int(np.max(triangles)) >= len(points)
    ):
        raise ValueError("mesh face index is outside the vertex array")
    rgb = _mesh_colors(colors, len(points))
    if not len(triangles):
        if max_samples and len(points) > max_samples:
            selected = np.linspace(
                0,
                len(points) - 1,
                num=max_samples,
                dtype=np.int64,
            )
            return points[selected].copy(), rgb[selected].copy()
        return points.copy(), rgb
    triangle_points = points[triangles]
    triangle_colors = rgb[triangles].astype(np.float64)
    barycentric = np.asarray(
        [
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (0.6, 0.2, 0.2),
            (0.2, 0.6, 0.2),
            (0.2, 0.2, 0.6),
        ],
        dtype=np.float64,
    )
    total_samples = len(points) + len(triangles) * len(barycentric)
    if max_samples and total_samples > max_samples:
        selected = np.linspace(
            0,
            total_samples - 1,
            num=max_samples,
            dtype=np.int64,
        )
        selected_vertices = selected[selected < len(points)]
        selected_surface = selected[selected >= len(points)] - len(points)
        face_indices = selected_surface // len(barycentric)
        weight_indices = selected_surface % len(barycentric)
        sample_weights = barycentric[weight_indices]
        selected_triangles = triangle_points[face_indices]
        selected_triangle_colors = triangle_colors[face_indices]
        samples = np.einsum("nv,nvc->nc", sample_weights, selected_triangles)
        sample_rgb = np.einsum(
            "nv,nvc->nc",
            sample_weights,
            selected_triangle_colors,
        )
        return (
            np.concatenate([points[selected_vertices], samples], axis=0),
            np.concatenate(
                [rgb[selected_vertices], np.rint(sample_rgb).astype(np.uint8)],
                axis=0,
            ),
        )
    samples = np.einsum("bvc,sv->bsc", triangle_points, barycentric).reshape(-1, 3)
    sample_rgb = np.einsum("bvc,sv->bsc", triangle_colors, barycentric).reshape(-1, 3)
    all_points = np.concatenate([points, samples], axis=0)
    all_colors = np.concatenate([rgb, np.rint(sample_rgb).astype(np.uint8)], axis=0)
    return all_points, all_colors


def _mesh_colors(colors: NDArray[np.generic] | None, count: int) -> NDArray[np.uint8]:
    if colors is None:
        return np.full((count, 3), 180, dtype=np.uint8)
    result = np.asarray(colors)
    if result.ndim != 2 or result.shape[0] != count or result.shape[1] < 3:
        raise ValueError("mesh colors must have one RGB row per vertex")
    result = result[:, :3]
    if np.issubdtype(result.dtype, np.floating) and np.max(result) <= 1.0:
        result = result * 255.0
    return np.asarray(np.clip(result, 0, 255), dtype=np.uint8)


def _coarse_scale(
    canonical: NDArray[np.float64], partial: NDArray[np.float64]
) -> float:
    canonical_extent = np.quantile(canonical, 0.95, axis=0) - np.quantile(
        canonical, 0.05, axis=0
    )
    partial_extent = np.quantile(partial, 0.95, axis=0) - np.quantile(
        partial, 0.05, axis=0
    )
    valid = canonical_extent > _EPSILON
    ratios = partial_extent[valid] / canonical_extent[valid]
    ratios = ratios[np.isfinite(ratios) & (ratios > _EPSILON)]
    if not len(ratios):
        raise ValueError("canonical/partial extents cannot initialize scale")
    return float(np.median(ratios))


def _render_points(
    points: NDArray[np.float64],
    colors: NDArray[np.uint8],
    projection: NDArray[np.float64],
    *,
    width: int,
    height: int,
    splat_radius: int,
    crop_box: tuple[int, int, int, int] | None = None,
    chunk_size: int = 131_072,
) -> tuple[NDArray[np.uint8], NDArray[np.int32]]:
    """Render legacy-exact projections with bounded center z-buffer chunks.

    ``chunk_size`` bounds the projected centers applied at once. Projection remains
    global so its BLAS shape and half-pixel rounding are identical to the production
    renderer that preceded chunked z-buffering. Square splats are resolved by an
    exact lexicographic min-dilation of the center buffer.
    """

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral):
        raise TypeError("chunk_size must be an integer")
    chunk_size = int(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if crop_box is None:
        x_min, y_min, x_max, y_max = 0, 0, width, height
    else:
        x_min, y_min, x_max, y_max = crop_box
        if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
            raise ValueError("crop_box must be a non-empty box inside the full image")
    render_width = x_max - x_min
    render_height = y_max - y_min
    image = np.zeros((render_height, render_width, 3), dtype=np.uint8)
    index_map = np.full((render_height, render_width), -1, dtype=np.int32)
    if not len(points):
        return image, index_map

    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)], axis=1
    )
    projected = homogeneous @ projection.T
    del homogeneous
    if np.nanmedian(projected[:, 2]) < 0.0:
        projected = -projected
    radius = max(splat_radius, 0)
    center_x_min = x_min - radius
    center_y_min = y_min - radius
    center_width = render_width + 2 * radius
    center_height = render_height + 2 * radius
    center_depth_buffer = np.full(
        center_width * center_height,
        np.inf,
        dtype=np.float64,
    )
    center_winner_indices = np.full(
        center_width * center_height,
        len(points),
        dtype=np.int64,
    )
    for start in range(0, len(points), chunk_size):
        stop = min(start + chunk_size, len(points))
        projected_chunk = projected[start:stop]
        depth = projected_chunk[:, 2]
        valid = np.isfinite(projected_chunk).all(axis=1) & (depth > _EPSILON)
        if not np.any(valid):
            continue
        valid_projected = projected_chunk[valid]
        z_values = valid_projected[:, 2]
        u_values = np.rint(valid_projected[:, 0] / z_values).astype(np.int64)
        v_values = np.rint(valid_projected[:, 1] / z_values).astype(np.int64)
        indices = np.flatnonzero(valid).astype(np.int64) + start
        inside = (
            (u_values >= center_x_min)
            & (u_values < x_max + radius)
            & (v_values >= center_y_min)
            & (v_values < y_max + radius)
        )
        if not np.any(inside):
            continue
        u_values = u_values[inside] - center_x_min
        v_values = v_values[inside] - center_y_min
        z_values = z_values[inside]
        indices = indices[inside]
        center_pixels = v_values * center_width + u_values

        # Keep the old stable order for exact depth ties: lower canonical indices win.
        lowered = z_values < center_depth_buffer[center_pixels]
        center_winner_indices[center_pixels[lowered]] = len(points)
        np.minimum.at(center_depth_buffer, center_pixels, z_values)
        at_minimum_depth = z_values == center_depth_buffer[center_pixels]
        np.minimum.at(
            center_winner_indices,
            center_pixels[at_minimum_depth],
            indices[at_minimum_depth],
        )

    del projected
    pixel_count = render_width * render_height
    if radius == 0:
        winner_indices = center_winner_indices
    else:
        depth_buffer = np.full(
            (render_height, render_width),
            np.inf,
            dtype=np.float64,
        )
        winner_grid = np.full(
            (render_height, render_width),
            len(points),
            dtype=np.int64,
        )
        center_depth_grid = center_depth_buffer.reshape(center_height, center_width)
        center_winner_grid = center_winner_indices.reshape(
            center_height,
            center_width,
        )
        for offset_y in range(2 * radius + 1):
            for offset_x in range(2 * radius + 1):
                candidate_depth = center_depth_grid[
                    offset_y : offset_y + render_height,
                    offset_x : offset_x + render_width,
                ]
                candidate_index = center_winner_grid[
                    offset_y : offset_y + render_height,
                    offset_x : offset_x + render_width,
                ]
                replace = (candidate_depth < depth_buffer) | (
                    (candidate_depth == depth_buffer) & (candidate_index < winner_grid)
                )
                depth_buffer[replace] = candidate_depth[replace]
                winner_grid[replace] = candidate_index[replace]
        winner_indices = winner_grid.reshape(pixel_count)

    occupied = winner_indices < len(points)
    image.reshape(-1, 3)[occupied] = colors[winner_indices[occupied]]
    index_map.reshape(-1)[occupied] = winner_indices[occupied].astype(np.int32)
    return image, index_map


def _expanded_mask_box(
    mask: NDArray[np.bool_], expansion: float
) -> tuple[int, int, int, int]:
    rows, columns = np.where(mask)
    x_min, x_max = int(np.min(columns)), int(np.max(columns)) + 1
    y_min, y_max = int(np.min(rows)), int(np.max(rows)) + 1
    pad_x = max(2, int(round((x_max - x_min) * expansion)))
    pad_y = max(2, int(round((y_max - y_min) * expansion)))
    return (
        max(0, x_min - pad_x),
        max(0, y_min - pad_y),
        min(mask.shape[1], x_max + pad_x),
        min(mask.shape[0], y_max + pad_y),
    )


def _crop_grid(
    *,
    source_width: int,
    source_height: int,
    crop_box: tuple[int, int, int, int],
) -> PixelGridMetadata:
    x_min, y_min, x_max, y_max = crop_box
    return PixelGridMetadata(
        source_resolution=(source_width, source_height),
        resized_resolution=(source_width, source_height),
        processed_resolution=(x_max - x_min, y_max - y_min),
        source_to_processed=(
            (1.0, 0.0, -float(x_min)),
            (0.0, 1.0, -float(y_min)),
            (0.0, 0.0, 1.0),
        ),
        resize_policy=ResizePolicy.NONE,
        resize_coordinate_convention=ResizeCoordinateConvention.ASYMMETRIC,
        crop_policy=CropPolicy.EXPLICIT,
        crop_box_xyxy=crop_box,
        padding_policy=PaddingPolicy.NONE,
        pixel_center_convention=PixelCenterConvention.INTEGER,
        pixel_index_convention=PixelIndexConvention.ZERO_BASED_XY,
    )
