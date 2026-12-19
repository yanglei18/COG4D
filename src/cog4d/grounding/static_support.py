"""Temporal static point selection for spatially aligned, fixed-camera tiles."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def weak_static_support(
    world: NDArray[np.float32],
    depth: NDArray[np.float32],
    confidence: NDArray[np.float32],
    excluded: NDArray[np.bool_],
    covered: NDArray[np.bool_],
    *,
    minimum_confidence: float = 0.3,
) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
    """Fill uncovered pixels with real observations from a depth consensus.

    Inputs are aligned fixed-camera tiles. World has shape (T, H, W, 3),
    depth (positive camera Z), probability and foreground exclusion (T, H, W).
    Covered (H, W) marks existing strong support. A strict majority of ALL
    frames must agree, including any occluded frames in the denominator.
    Returns the new pixel mask and corresponding world points in raster order.
    For dense reconstruction pass zero and an empty coverage mask. In this
    case positive depth and temporal consensus still apply to every pixel.
    """
    if not 0 <= minimum_confidence <= 1:
        raise ValueError("minimum_confidence must be a probability")
    if depth.ndim != 3 or not depth.shape[0] or world.shape != (*depth.shape, 3):
        raise ValueError("expected a nonempty time axis and aligned XYZ and depth")
    if confidence.shape != depth.shape or excluded.shape != depth.shape:
        raise ValueError("confidence and exclusion must match depth")
    if (
        covered.shape != depth.shape[1:]
        or covered.dtype != bool
        or excluded.dtype != bool
    ):
        raise ValueError("expected aligned boolean exclusion and coverage masks")
    valid = (
        ~covered[None]
        & ~excluded
        & np.isfinite(depth)
        & (depth > 0)
        & (confidence >= minimum_confidence)
        & (confidence <= 1)
        & np.isfinite(world).all(axis=-1)
    )
    half = len(depth) // 2
    candidates = valid.sum(axis=0) > half
    if not candidates.any():
        return candidates, np.empty((0, 3), dtype=np.float32)
    z = np.where(valid[:, candidates], depth[:, candidates], np.nan)
    median = np.nanmedian(z, axis=0)
    delta = np.abs(z - median)
    agrees = delta <= 0.02 * median
    accepted = agrees.sum(axis=0) > half
    chosen = np.argmin(
        np.where(agrees[:, accepted], delta[:, accepted], np.inf), axis=0
    )
    candidates[candidates] = accepted
    y, x = np.nonzero(candidates)
    return candidates, world[chosen, y, x]
