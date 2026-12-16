"""Alignment of independent completions of the same rigid object."""

from __future__ import annotations

from itertools import product

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]


def align_axial_frames(
    vertices: Points, surface: Points, anchor: Points, rotation_hint: Points
) -> Points:
    """Match elongated, nearly circular shapes without unstable radial PCA axes.

    Use the single identifiable axis, retaining the rotation hint for twist.
    Axis sign comes from the hint. Reject transverse or ambiguous hints,
    near-spheres and flattened objects. Inputs are area samples as in
    align_principal_frames.
    """
    if (
        rotation_hint.shape != (3, 3)
        or not np.allclose(rotation_hint.T @ rotation_hint, np.eye(3), atol=1e-4)
        or np.linalg.det(rotation_hint) < 0
    ):
        raise ValueError("Expected a proper rotation")
    for x in (vertices, surface, anchor):
        if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite nonempty Nx3 points")

    def axis(points: Points) -> tuple[Points, Points, float]:
        if len(points) < 32:
            raise ValueError("Insufficient surface samples")
        values, axes = np.linalg.eigh(np.cov(points.T))
        if values[0] <= 0 or values[1] > 1.5 * values[0] or values[2] < 2 * values[1]:
            raise ValueError("Expected an elongated, roughly circular object")
        direction = axes[:, -1]
        lo, hi = np.quantile(points @ direction, [0.005, 0.995])
        mean = points.mean(0)
        center = mean + direction * (0.5 * (lo + hi) - mean @ direction)
        return direction, center, float(hi - lo)

    src, origin, length = axis(surface)
    dst, target, expected = axis(anchor)
    tilted = rotation_hint @ src
    cosine = float(tilted @ dst)
    if min(length, expected) <= 0 or abs(cosine) < 0.5:
        raise ValueError("Ambiguous axis or rotation hint")
    # Shortest rotation from the hinted axis to the signed target axis.
    x, y, z = np.cross(tilted, dst * np.sign(cosine))
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = (np.eye(3) + skew + skew @ skew / (1 + abs(cosine))) @ rotation_hint
    return np.asarray(
        (vertices - origin) @ rotation.T * (expected / length) + target, dtype=float
    )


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
