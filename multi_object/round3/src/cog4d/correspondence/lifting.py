"""Lift matched pixels through render indices and scene pointmaps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.correspondence import PairMatchPayload
from cog4d.contracts.pixels import PixelGridMetadata, PixelIndexConvention


class RenderPointLookup(Protocol):
    """Minimal render state required to lift matched pixels into canonical 3D."""

    @property
    def candidate_index(self) -> int: ...

    @property
    def pixel_grid(self) -> PixelGridMetadata: ...

    @property
    def point_index(self) -> NDArray[np.int32]: ...

    @property
    def canonical_points(self) -> NDArray[np.float64]: ...


@dataclass(frozen=True, slots=True)
class LiftedCorrespondences:
    canonical_points: NDArray[np.float64]
    scene_points: NDArray[np.float64]
    weights: NDArray[np.float64]
    observation_source_pixels: NDArray[np.int64]
    rendering_pixels: NDArray[np.int64]

    def __post_init__(self) -> None:
        canonical = np.asarray(self.canonical_points, dtype=np.float64).copy()
        scene = np.asarray(self.scene_points, dtype=np.float64).copy()
        weights = np.asarray(self.weights, dtype=np.float64).reshape(-1).copy()
        observation = np.asarray(self.observation_source_pixels, dtype=np.int64).copy()
        rendering = np.asarray(self.rendering_pixels, dtype=np.int64).copy()
        count = len(canonical)
        if canonical.shape != (count, 3) or scene.shape != (count, 3):
            raise ValueError("lifted 3D points must have shape [N, 3]")
        if weights.shape != (count,) or observation.shape != (count, 2):
            raise ValueError("lifted weights/pixels must match 3D support")
        if rendering.shape != (count, 2):
            raise ValueError("rendering pixels must match 3D support")
        if not np.isfinite(canonical).all() or not np.isfinite(scene).all():
            raise ValueError("lifted points must be finite")
        if not np.isfinite(weights).all() or np.any(weights < 0.0):
            raise ValueError("lifted weights must be finite and non-negative")
        for value in (canonical, scene, weights, observation, rendering):
            value.setflags(write=False)
        object.__setattr__(self, "canonical_points", canonical)
        object.__setattr__(self, "scene_points", scene)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "observation_source_pixels", observation)
        object.__setattr__(self, "rendering_pixels", rendering)


def lift_matches_to_3d(
    *,
    payload: PairMatchPayload,
    candidate: RenderPointLookup,
    scene_pointmap: NDArray[np.floating],
    scene_confidence: NDArray[np.floating],
    scene_validity: NDArray[np.bool_],
    observation_mask: NDArray[np.bool_] | None = None,
) -> LiftedCorrespondences:
    """Build canonical-to-scene pairs without assuming shared pixel indices."""

    request = payload.request
    if request.candidate_index != candidate.candidate_index:
        raise ValueError("matcher payload and render candidate identities differ")
    if request.rendering_grid != candidate.pixel_grid:
        raise ValueError("matcher payload and render candidate pixel grids differ")
    pointmap = np.asarray(scene_pointmap, dtype=np.float64)
    confidence = np.asarray(scene_confidence, dtype=np.float64)
    validity = np.asarray(scene_validity, dtype=np.bool_)
    if pointmap.ndim != 3 or pointmap.shape[2] != 3:
        raise ValueError("scene pointmap must have shape [H, W, 3]")
    if confidence.shape != pointmap.shape[:2] or validity.shape != pointmap.shape[:2]:
        raise ValueError("scene confidence/validity must match pointmap")
    mask = (
        None
        if observation_mask is None
        else np.asarray(observation_mask, dtype=np.bool_)
    )
    if mask is not None and mask.shape != pointmap.shape[:2]:
        raise ValueError("observation mask must match scene pointmap")

    inverse_observation = np.linalg.inv(
        np.asarray(request.observation_grid.source_to_processed, dtype=np.float64)
    )
    canonical_points: list[NDArray[np.float64]] = []
    scene_points: list[NDArray[np.float64]] = []
    weights: list[float] = []
    observation_pixels: list[tuple[int, int]] = []
    rendering_pixels: list[tuple[int, int]] = []
    used_pairs: set[tuple[int, int, int, int]] = set()
    for match in payload.matches:
        render_x, render_y = _xy_pixel(match.rendering_pixel, request.rendering_grid)
        render_column = int(np.rint(render_x))
        render_row = int(np.rint(render_y))
        if not _inside(render_row, render_column, candidate.point_index.shape):
            continue
        canonical_index = int(candidate.point_index[render_row, render_column])
        if canonical_index < 0:
            continue

        observation_x, observation_y = _xy_pixel(
            match.observation_pixel, request.observation_grid
        )
        source = inverse_observation @ np.array(
            [observation_x, observation_y, 1.0], dtype=np.float64
        )
        source_column = int(np.rint(source[0] / source[2]))
        source_row = int(np.rint(source[1] / source[2]))
        if not _inside(source_row, source_column, pointmap.shape[:2]):
            continue
        if not validity[source_row, source_column]:
            continue
        if mask is not None and not mask[source_row, source_column]:
            continue
        scene_point = pointmap[source_row, source_column]
        if not np.isfinite(scene_point).all():
            continue
        key = (source_row, source_column, render_row, render_column)
        if key in used_pairs:
            continue
        used_pairs.add(key)
        canonical_points.append(candidate.canonical_points[canonical_index])
        scene_points.append(scene_point)
        weights.append(
            float(
                np.clip(
                    match.confidence * confidence[source_row, source_column],
                    0.0,
                    1.0,
                )
            )
        )
        observation_pixels.append((source_column, source_row))
        rendering_pixels.append((render_column, render_row))
    return LiftedCorrespondences(
        canonical_points=np.asarray(canonical_points, dtype=np.float64).reshape(-1, 3),
        scene_points=np.asarray(scene_points, dtype=np.float64).reshape(-1, 3),
        weights=np.asarray(weights, dtype=np.float64),
        observation_source_pixels=np.asarray(
            observation_pixels, dtype=np.int64
        ).reshape(-1, 2),
        rendering_pixels=np.asarray(rendering_pixels, dtype=np.int64).reshape(-1, 2),
    )


def _xy_pixel(
    value: tuple[float, float], grid: PixelGridMetadata
) -> tuple[float, float]:
    if grid.pixel_index_convention is PixelIndexConvention.ZERO_BASED_XY:
        return value
    return value[1], value[0]


def _inside(row: int, column: int, shape: tuple[int, ...]) -> bool:
    return 0 <= row < shape[0] and 0 <= column < shape[1]
