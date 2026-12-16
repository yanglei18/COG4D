"""Experimental canonical axis scaling using fixed poses and visible points."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]


def fit_visible_axes(surface: Points, training: Mapping[int, Points]) -> Points:
    """Return three positive axis factors around the canonical origin.

    Fit on training frames only. Each frame contributes a median nearest-surface
    distance, independently of point count. Keep the prior on unsupported axes
    via a quadratic penalty. Validate the result separately with select_by_track.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    frames = [training[k] for k in sorted(training)]
    for points in [surface, *frames]:
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite Nx3 points")
    frames = [x for x in frames if len(x) >= 32]
    span = float(np.max(np.ptp(surface, axis=0))) if len(surface) else 0.0
    if span <= 0 or not np.isfinite(span):
        raise ValueError("Degenerate surface")
    factors = np.ones(3)
    if len(frames) < 10:
        return factors

    def loss(scale: Points) -> float:
        tree = cKDTree(surface * scale)
        errors = [np.median(tree.query(x)[0]) for x in frames]
        return float(np.median(errors) / span + 0.02 * np.sum((scale - 1) ** 2))

    best = loss(factors)
    for step in (0.12, 0.06, 0.03, 0.015):
        for axis in range(3):
            center = factors.copy()
            for sign in (-1, 1):
                trial = center.copy()
                trial[axis] += sign * step
                value = loss(trial)
                if value < best:
                    best, factors = value, trial
    return factors
