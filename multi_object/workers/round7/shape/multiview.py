"""Experimental alignment of a second completion of a rigid asymmetric object."""

from __future__ import annotations

from itertools import product

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]


def align_principal_frames(
    vertices: Points, surface: Points, anchor: Points, rotation_hint: Points
) -> Points:
    """Match a new reference to a fixed canonical mesh by its principal axes.

    Surface and anchor must be area samples, expressed in their respective
    canonical frames. The source-to-anchor rotation hint uses column vectors
    and resolves signs only. Preserve the new shape's proportions, normalizing
    the robust longest dimension. Reject ambiguous symmetric objects.
    """
    if (
        rotation_hint.shape != (3, 3)
        or not np.allclose(rotation_hint.T @ rotation_hint, np.eye(3), atol=1e-4)
        or np.linalg.det(rotation_hint) < 0
    ):
        raise ValueError("Expected a proper rotation")
    for points in (vertices, surface, anchor):
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected finite nonempty Nx3 points")

    def frame(points: Points) -> tuple[Points, Points, float]:
        if len(points) < 32:
            raise ValueError("Insufficient surface samples")
        values, axes = np.linalg.eigh(np.cov(points.T))
        if values[0] <= 0 or np.any(values[1:] <= 1.1 * values[:-1]):
            raise ValueError("Ambiguous principal axes")
        lo, hi = np.quantile(points @ axes, [0.005, 0.995], axis=0)
        center = (lo + hi) @ axes.T / 2
        return axes, center, float(hi[-1] - lo[-1])

    src, origin, length = frame(surface)
    dst, target, expected = frame(anchor)
    if min(length, expected) <= 0:
        raise ValueError("Degenerate surface extent")
    options = (dst @ np.diag(signs) @ src.T for signs in product((-1, 1), repeat=3))
    rotation = min(
        (r for r in options if np.linalg.det(r) > 0),
        key=lambda r: np.linalg.norm(r - rotation_hint),
    )
    aligned = ((vertices - origin) @ rotation.T) * (expected / length) + target
    return np.asarray(aligned, dtype=np.float64)
