"""Pure NumPy helpers for lifting image masks into partial point clouds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class LiftedCloud:
    """A point cloud together with the pixels that produced it."""

    points: NDArray[np.float32]
    pixel_indices_yx: NDArray[np.int64]
    support_mask: NDArray[np.bool_]
    colors: NDArray[np.generic] | None
    mask_pixels: int
    geometry_valid_pixels: int

    @property
    def point_count(self) -> int:
        return int(self.points.shape[0])

    @property
    def valid_ratio(self) -> float:
        if self.mask_pixels == 0:
            return 0.0
        return float(self.point_count) / float(self.mask_pixels)


@dataclass(frozen=True)
class RawOwnedClouds:
    """Source-faithful raw support and duplicate-free owned support."""

    track_id: int
    raw_mask: NDArray[np.bool_]
    owned_mask: NDArray[np.bool_]
    raw_cloud: LiftedCloud
    owned_cloud: LiftedCloud


def _readonly(array: NDArray[np.generic]) -> NDArray[np.generic]:
    result = np.asarray(array).copy()
    result.setflags(write=False)
    return result


def _bool_mask(
    mask: ArrayLike,
    shape: tuple[int, int],
    *,
    name: str,
) -> NDArray[np.bool_]:
    result = np.asarray(mask, dtype=bool)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    return result


def valid_geometry_mask(
    pointmap: ArrayLike,
    *,
    validity_mask: ArrayLike | None = None,
    require_positive_depth: bool = True,
) -> NDArray[np.bool_]:
    """Return pixels with finite XYZ and, by default, positive Z depth."""

    points = np.asarray(pointmap)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"pointmap must have shape [H, W, 3], got {points.shape}")
    valid = np.isfinite(points).all(axis=2)
    if require_positive_depth:
        valid &= points[..., 2] > 0
    if validity_mask is not None:
        valid &= _bool_mask(validity_mask, points.shape[:2], name="validity_mask")
    return np.asarray(_readonly(valid), dtype=bool)


def lift_mask(
    pointmap: ArrayLike,
    mask: ArrayLike,
    *,
    confidence: ArrayLike | None = None,
    min_confidence: float | None = None,
    validity_mask: ArrayLike | None = None,
    colors: ArrayLike | None = None,
    require_positive_depth: bool = True,
) -> LiftedCloud:
    """Lift a mask while applying explicit geometry and confidence gates.

    No resizing is performed. Pixel-aligned inputs must have identical spatial
    shapes so a caller cannot silently hide an upstream coordinate mismatch.
    """

    points = np.asarray(pointmap)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"pointmap must have shape [H, W, 3], got {points.shape}")
    shape = (int(points.shape[0]), int(points.shape[1]))
    raw_mask = _bool_mask(mask, shape, name="mask")
    geometry_valid = np.asarray(
        valid_geometry_mask(
            points,
            validity_mask=validity_mask,
            require_positive_depth=require_positive_depth,
        )
    )
    support = raw_mask & geometry_valid

    if min_confidence is not None:
        threshold = float(min_confidence)
        if not np.isfinite(threshold):
            raise ValueError("min_confidence must be finite")
        if confidence is None:
            raise ValueError("confidence is required when min_confidence is set")
        confidence_array = np.asarray(confidence)
        if confidence_array.shape != shape:
            raise ValueError(
                f"confidence must have shape {shape}, got {confidence_array.shape}"
            )
        support &= np.isfinite(confidence_array) & (confidence_array >= threshold)

    color_values: NDArray[np.generic] | None = None
    if colors is not None:
        color_array = np.asarray(colors)
        if color_array.ndim < 2 or color_array.shape[:2] != shape:
            raise ValueError(
                f"colors must start with spatial shape {shape}, got {color_array.shape}"
            )
        color_values = _readonly(color_array[support])

    ys, xs = np.nonzero(support)
    pixel_indices = np.column_stack((ys, xs)).astype(np.int64, copy=False)
    lifted_points = np.asarray(points[support], dtype=np.float32).reshape(-1, 3)
    return LiftedCloud(
        points=np.asarray(_readonly(lifted_points), dtype=np.float32),
        pixel_indices_yx=np.asarray(_readonly(pixel_indices), dtype=np.int64),
        support_mask=np.asarray(_readonly(support), dtype=bool),
        colors=color_values,
        mask_pixels=int(np.count_nonzero(raw_mask)),
        geometry_valid_pixels=int(np.count_nonzero(raw_mask & geometry_valid)),
    )


def lift_raw_and_owned_masks(
    pointmap: ArrayLike,
    raw_masks: ArrayLike,
    owned_masks: ArrayLike,
    *,
    track_ids: Sequence[int] | None = None,
    confidence: ArrayLike | None = None,
    min_confidence: float | None = None,
    validity_mask: ArrayLike | None = None,
    colors: ArrayLike | None = None,
    require_positive_depth: bool = True,
) -> tuple[RawOwnedClouds, ...]:
    """Lift raw and ownership-resolved masks without changing raw support."""

    raw = np.asarray(raw_masks, dtype=bool)
    owned = np.asarray(owned_masks, dtype=bool)
    if raw.ndim != 3:
        raise ValueError(f"raw_masks must have shape [N, H, W], got {raw.shape}")
    if owned.shape != raw.shape:
        raise ValueError(f"owned_masks must have shape {raw.shape}, got {owned.shape}")
    if np.any(owned & ~raw):
        raise ValueError("each owned mask must be a subset of its raw mask")

    count = int(raw.shape[0])
    ids = (
        tuple(range(count))
        if track_ids is None
        else tuple(int(item) for item in track_ids)
    )
    if len(ids) != count:
        raise ValueError(f"track_ids must contain {count} entries, got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("track_ids must be unique after integer normalization")
    if any(track_id < 0 for track_id in ids):
        raise ValueError("track_ids must be non-negative")

    pairs: list[RawOwnedClouds] = []
    for index, track_id in enumerate(ids):
        pairs.append(
            RawOwnedClouds(
                track_id=track_id,
                raw_mask=np.asarray(_readonly(raw[index]), dtype=bool),
                owned_mask=np.asarray(_readonly(owned[index]), dtype=bool),
                raw_cloud=lift_mask(
                    pointmap,
                    raw[index],
                    confidence=confidence,
                    min_confidence=min_confidence,
                    validity_mask=validity_mask,
                    colors=colors,
                    require_positive_depth=require_positive_depth,
                ),
                owned_cloud=lift_mask(
                    pointmap,
                    owned[index],
                    confidence=confidence,
                    min_confidence=min_confidence,
                    validity_mask=validity_mask,
                    colors=colors,
                    require_positive_depth=require_positive_depth,
                ),
            )
        )
    return tuple(pairs)


__all__ = [
    "LiftedCloud",
    "RawOwnedClouds",
    "lift_mask",
    "lift_raw_and_owned_masks",
    "valid_geometry_mask",
]
