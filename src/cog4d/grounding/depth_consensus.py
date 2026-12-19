"""Single-view depth consensus for a shared object scale and camera-ray poses."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

_MIN_OBJECT_PIXELS = 512
_MIN_FRAMES = 5
_MAX_FACTOR = 1.25


def measure_depth_delta(
    raw: NDArray[np.float32],
    depth: NDArray[np.float32],
    background: NDArray[np.bool_],
    mask: NDArray[np.bool_],
) -> float | None:
    """Align depth on usable background and measure the object's median log ratio."""
    if raw.ndim != 2 or any(a.shape != raw.shape for a in (depth, background, mask)):
        raise ValueError("Depth maps and masks must share a 2D grid")
    if raw.dtype != np.float32 or depth.dtype != np.float32:
        raise TypeError("Depth maps must be float32")
    if background.dtype != np.bool_ or mask.dtype != np.bool_:
        raise TypeError("Background and object masks must be boolean")

    good = (depth > 0) & np.isfinite(depth) & (raw > 0) & np.isfinite(raw)
    keep = background & good
    if 2 * np.count_nonzero(keep) <= raw.size:
        raise ValueError("Valid background must cover more than half the image")
    obj = mask & good
    if np.count_nonzero(obj) < _MIN_OBJECT_PIXELS:
        return None
    ratio = np.median(raw[keep] / depth[keep])
    return float(np.median(np.log(depth[obj] * ratio / raw[obj])))


def track_depth_factor(deltas: Sequence[tuple[float, float]]) -> float:
    """Vote on paired frame estimates with the original video as a zero reference."""
    if len(deltas) == 0:
        return 1.0
    pairs = np.asarray(deltas, dtype=np.float64)
    if pairs.shape != (len(deltas), 2) or not np.isfinite(pairs).all():
        raise ValueError("Each frame must provide two finite log deltas")
    if len(pairs) < _MIN_FRAMES:
        return 1.0
    estimates = np.median(np.column_stack((np.zeros(len(pairs)), pairs)), axis=1)
    median = np.median(estimates)
    # Zero estimates abstain but still count towards the required two thirds.
    votes = np.count_nonzero(estimates * median > 0)
    if 3 * votes < 2 * len(pairs):
        return 1.0
    with np.errstate(over="ignore"):
        return float(np.clip(np.exp(median), 1 / _MAX_FACTOR, _MAX_FACTOR))


def correct_depth(
    scale: float, translation: ArrayLike, camera_center: ArrayLike, factor: float
) -> tuple[float, NDArray[np.float64]]:
    """Scale a pose about its camera center, preserving the projected object."""
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(factor) or factor <= 0:
        raise ValueError("Scale and factor must be finite and positive")
    point = np.asarray(translation, dtype=np.float64)
    center = np.asarray(camera_center, dtype=np.float64)
    for vector in (point, center):
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("Translation and camera center must be finite 3-vectors")
    if factor == 1.0:
        return scale, point.copy()
    return scale * factor, center + factor * (point - center)
