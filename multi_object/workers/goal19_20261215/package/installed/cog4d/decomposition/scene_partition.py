"""Exhaustive foreground/environment/unknown/invalid scene partitioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

DilationMetric = Literal["chebyshev", "manhattan"]


@dataclass(frozen=True)
class ScenePartition:
    """Four disjoint masks and the auxiliary masks used to derive them."""

    raw_foreground_union: NDArray[np.bool_]
    owned_foreground: NDArray[np.bool_]
    background_exclusion: NDArray[np.bool_]
    unowned_environment: NDArray[np.bool_]
    excluded_or_unknown: NDArray[np.bool_]
    invalid_geometry: NDArray[np.bool_]

    @property
    def counts(self) -> dict[str, int]:
        return {
            "owned_foreground": int(np.count_nonzero(self.owned_foreground)),
            "unowned_environment": int(np.count_nonzero(self.unowned_environment)),
            "excluded_or_unknown": int(np.count_nonzero(self.excluded_or_unknown)),
            "invalid": int(np.count_nonzero(self.invalid_geometry)),
        }

    @property
    def pixel_count(self) -> int:
        return int(self.owned_foreground.size)


def _readonly(array: NDArray[np.generic]) -> NDArray[np.generic]:
    result = np.asarray(array).copy()
    result.setflags(write=False)
    return result


def _mask_union(
    masks: ArrayLike,
    shape: tuple[int, int],
    *,
    name: str,
) -> NDArray[np.bool_]:
    array = np.asarray(masks, dtype=bool)
    if array.ndim == 2:
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
        return array
    if array.ndim == 3:
        if array.shape[1:] != shape:
            raise ValueError(
                f"{name} must have trailing shape {shape}, got {array.shape}"
            )
        return np.asarray(np.any(array, axis=0), dtype=np.bool_)
    raise ValueError(f"{name} must have shape [H, W] or [N, H, W], got {array.shape}")


def dilate_mask(
    mask: ArrayLike,
    radius: int,
    *,
    metric: DilationMetric = "chebyshev",
) -> NDArray[np.bool_]:
    """Dilate a 2D mask without Pillow or SciPy.

    ``chebyshev`` uses a square kernel; ``manhattan`` uses a diamond kernel.
    """

    source = np.asarray(mask, dtype=bool)
    if source.ndim != 2:
        raise ValueError(f"mask must be 2D, got {source.shape}")
    if isinstance(radius, (bool, np.bool_)) or int(radius) != radius or int(radius) < 0:
        raise ValueError(f"radius must be a non-negative integer, got {radius!r}")
    radius_int = int(radius)
    if metric not in {"chebyshev", "manhattan"}:
        raise ValueError(f"unsupported dilation metric: {metric!r}")
    if radius_int == 0 or source.size == 0:
        return np.asarray(_readonly(source), dtype=bool)

    height, width = source.shape
    padded = np.pad(source, radius_int, mode="constant", constant_values=False)
    result = np.zeros_like(source, dtype=bool)
    for offset_y in range(-radius_int, radius_int + 1):
        for offset_x in range(-radius_int, radius_int + 1):
            if metric == "manhattan" and abs(offset_y) + abs(offset_x) > radius_int:
                continue
            start_y = radius_int + offset_y
            start_x = radius_int + offset_x
            result |= padded[start_y : start_y + height, start_x : start_x + width]
    return np.asarray(_readonly(result), dtype=bool)


def assert_partition_invariant(partition: ScenePartition) -> None:
    """Raise if the four semantic masks are not disjoint and exhaustive."""

    masks = (
        partition.owned_foreground,
        partition.unowned_environment,
        partition.excluded_or_unknown,
        partition.invalid_geometry,
    )
    shape = masks[0].shape
    if any(mask.shape != shape for mask in masks):
        raise ValueError("all partition masks must have the same shape")
    membership_count = np.sum(np.stack(masks, axis=0), axis=0, dtype=np.uint8)
    if not np.all(membership_count == 1):
        bad_pixels = int(np.count_nonzero(membership_count != 1))
        raise ValueError(
            "partition must assign every pixel to exactly one class; "
            f"bad_pixels={bad_pixels}"
        )


def build_scene_partition(
    valid_geometry: ArrayLike,
    raw_masks: ArrayLike,
    owned_masks: ArrayLike,
    *,
    dilation_radius: int = 0,
    dilation_metric: DilationMetric = "chebyshev",
    additional_exclusion: ArrayLike | None = None,
) -> ScenePartition:
    """Build the V1 four-way partition over every image pixel.

    The raw foreground union defines background exclusion. Owned masks only
    define duplicate-free per-object foreground and must remain a raw subset.
    """

    valid = np.asarray(valid_geometry, dtype=bool)
    if valid.ndim != 2:
        raise ValueError(f"valid_geometry must be 2D, got {valid.shape}")
    shape = (int(valid.shape[0]), int(valid.shape[1]))
    raw_union = _mask_union(raw_masks, shape, name="raw_masks")
    owned_union = _mask_union(owned_masks, shape, name="owned_masks")
    if np.any(owned_union & ~raw_union):
        raise ValueError(
            "owned foreground must be a subset of the raw foreground union"
        )

    background_exclusion = np.asarray(
        dilate_mask(raw_union, dilation_radius, metric=dilation_metric),
        dtype=bool,
    ).copy()
    if additional_exclusion is not None:
        extra = np.asarray(additional_exclusion, dtype=bool)
        if extra.shape != shape:
            raise ValueError(
                f"additional_exclusion must have shape {shape}, got {extra.shape}"
            )
        background_exclusion |= extra

    invalid = ~valid
    owned_foreground = valid & owned_union
    unowned_environment = valid & ~background_exclusion
    excluded_or_unknown = valid & background_exclusion & ~owned_foreground
    partition = ScenePartition(
        raw_foreground_union=np.asarray(_readonly(raw_union), dtype=bool),
        owned_foreground=np.asarray(_readonly(owned_foreground), dtype=bool),
        background_exclusion=np.asarray(_readonly(background_exclusion), dtype=bool),
        unowned_environment=np.asarray(_readonly(unowned_environment), dtype=bool),
        excluded_or_unknown=np.asarray(_readonly(excluded_or_unknown), dtype=bool),
        invalid_geometry=np.asarray(_readonly(invalid), dtype=bool),
    )
    assert_partition_invariant(partition)
    return partition


__all__ = [
    "DilationMetric",
    "ScenePartition",
    "assert_partition_invariant",
    "build_scene_partition",
    "dilate_mask",
]
