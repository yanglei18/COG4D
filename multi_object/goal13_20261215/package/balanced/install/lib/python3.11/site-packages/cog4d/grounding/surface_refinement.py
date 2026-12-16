"""Optional canonical mesh refinement from a single stream of visible points."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]
Observation = tuple[int, Points, Points, Points]
_SPACING = 0.055


@dataclass(frozen=True)
class SurfaceRefinement:
    """Vertex replacement and diagnostics in units of the prior sample extent.

    A rejected fit has no replacement. The two columns of held_errors are
    the original and proposed clipped distances on the same held frames.
    """

    vertices: Points | None
    extent: float
    frames: int
    points: int
    gradient_bound: float
    max_shift: float
    held_errors: Points
    held_gain: float
    held_wins: float


@dataclass(frozen=True)
class _Field:
    start: Points
    offsets: Points
    frames: int
    points: int
    bound: float

    def apply(self, x: Points) -> Points:
        from scipy.ndimage import map_coordinates  # type: ignore[import-untyped]

        ijk = ((x - self.start) / _SPACING).T
        shift = [
            map_coordinates(self.offsets[..., j], ijk, order=1, mode="nearest")
            for j in range(3)
        ]
        return np.asarray(x + np.stack(shift, axis=1))


def _fit(samples: Points, views: list[Points]) -> _Field | None:
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    tree = cKDTree(samples)
    start = samples.min(0) - 5 * _SPACING
    size = np.ceil((samples.max(0) - start) / _SPACING + 6).astype(int)
    total = np.zeros((*size, 4))
    frames = points = 0
    for x in views:
        d, j = tree.query(x)
        valid = d < 0.09
        if valid.mean() < 0.55:
            continue
        y = samples[j[valid]]
        delta = x[valid] - y
        # Remove a common translation error before fitting local displacement.
        delta -= np.median(delta, axis=0)
        valid = np.linalg.norm(delta, axis=1) < 0.065
        y, delta = y[valid], delta[valid]
        if len(y) < 256:
            continue
        w = 1 / (1 + (np.linalg.norm(delta, axis=1) / 0.032) ** 2)
        ids = tuple(np.rint((y - start) / _SPACING).astype(int).T)
        acc = np.zeros_like(total)
        np.add.at(acc, ids, np.c_[delta * w[:, None], w])
        # Cap the influence of a single frame at each grid node.
        total += acc / np.maximum(acc[..., 3:] / 4, 1)
        frames += 1
        points += len(y)
    if frames < 10:
        return None
    smooth = gaussian_filter(total, sigma=(0.85, 0.85, 0.85, 0), truncate=3)
    offsets = smooth[..., :3] / (smooth[..., 3:] + 0.055 * frames)
    # The maximum norm along each axis bounds the corresponding derivative
    # of the trilinear interpolant. Limit their combined Frobenius bound.
    bound = float(
        np.linalg.norm(
            [
                np.linalg.norm(np.diff(offsets, axis=k), axis=3).max() / _SPACING
                for k in range(3)
            ]
        )
    )
    offsets *= min(1.0, 0.55 / max(bound, 1e-12))
    return _Field(start, offsets, frames, points, min(bound, 0.55))


def _errors(surface: Points, held: list[Points]) -> Points:
    from scipy.spatial import cKDTree

    tree = cKDTree(surface)
    return np.asarray([np.minimum(tree.query(a)[0], 0.06).mean() for a in held])


def _xyz(x: Points) -> Points:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("expected finite XYZ rows")
    return a


def refine_surface(
    vertices: Points,
    surface: Points,
    scale: float,
    observations: Iterable[Observation],
) -> SurfaceRefinement | None:
    """Fit one smooth displacement field and test it on interleaved frames.

    Supply unscaled canonical vertices and area samples (65,536 for G10).
    Each observation is a strictly increasing nonnegative frame index, visible
    camera XYZ points, and camera-from-object rotation and translation, with
    camera_xyz = (scale * canonical_xyz) @ rotation.T + translation. Shuffle
    camera points deterministically beforehand; at most 2,048 are used per frame.

    Returns None for insufficient evidence. On acceptance, use the returned
    vertices with the original faces, colors, scale and poses. Requires SciPy.
    """
    vertices, surface = _xyz(vertices), _xyz(surface)
    if not len(vertices) or len(surface) < 512 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected a mesh, at least 512 samples and a positive scale")
    extent = float(np.max(np.ptp(surface, axis=0)))
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("degenerate surface extent")
    train: list[Points] = []
    held: list[Points] = []
    previous = -1
    for i, points, rotation, translation in observations:
        if not isinstance(i, (int, np.integer)) or i <= previous:
            raise ValueError("expected increasing nonnegative frame indices")
        previous = i
        x = _xyz(points)
        r, b = np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float)
        if (
            r.shape != (3, 3)
            or b.shape != (3,)
            or not np.isfinite(b).all()
            or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-4)
            or np.linalg.det(r) < 0
        ):
            raise ValueError("expected a proper camera rotation and translation")
        if len(x) >= 512:
            view = (x[:2048] - b) @ r / (extent * scale)
            (held if (i // 10) % 3 == 1 else train).append(view)
    if len(train) < 12 or len(held) < 8:
        return None
    samples = surface / extent
    field = _fit(samples, train)
    if field is None:
        return None
    candidate = field.apply(samples)
    before, after = _errors(samples, held), _errors(candidate, held)
    gain = float(np.median(1 - after / np.maximum(before, 1e-15)))
    wins = float(np.mean(after < before))
    updated = None
    if gain > 0.01 and wins >= 0.65:
        updated = field.apply(vertices / extent) * extent
    return SurfaceRefinement(
        updated,
        extent,
        field.frames,
        field.points,
        field.bound,
        float(np.linalg.norm(candidate - samples, axis=1).max()),
        np.c_[before, after],
        gain,
        wins,
    )
