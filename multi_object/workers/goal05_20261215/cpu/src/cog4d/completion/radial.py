"""Optional three-seed SAM3D fusion for dense, approximately star-shaped meshes."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.consensus import Points, _points


def radial_median(
    single: NDArray[np.floating[Any]],
    second: NDArray[np.floating[Any]],
    third: NDArray[np.floating[Any]],
    *,
    smooth: bool = True,
) -> Points:
    """Keep the first mesh's connectivity, updating radii supported by both peers.

    All three completions must already be in the same coordinate system. Use only
    on closed objects with one exterior surface per ray, not hollow or articulated
    shapes. The caller retains the original mesh if the support check fails.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    anchor = _points(single)
    center = (anchor.min(axis=0) + anchor.max(axis=0)) * 0.5

    def polar(points: Points) -> tuple[Points, Points]:
        rays = points - center
        radii = np.linalg.norm(rays, axis=1)
        if np.any(radii == 0) or not np.isfinite(radii).all():
            raise ValueError("Invalid radial mesh")
        return rays / radii[:, None], radii

    directions, radius = polar(anchor)
    samples = [radius]
    supported = np.ones(len(anchor), dtype=bool)
    for candidate in (second, third):
        rays, lengths = polar(_points(candidate))
        tree = cKDTree(rays)
        estimate = radius.copy()
        for start in range(0, len(radius), 32768):
            block = slice(start, start + 32768)
            distances, indices = tree.query(directions[block], k=min(len(rays), 16))
            if distances.ndim == 1:
                distances, indices = distances[:, None], indices[:, None]
            # Smooth the radial field across nearby rays, preserving exact matches.
            weights = 1 / np.maximum(distances, 1e-10) ** 2
            estimate[block] = (weights * lengths[indices]).sum(axis=1) / weights.sum(
                axis=1
            )
            supported[block] &= distances[:, 0] <= 0.05
        samples.append(estimate)
    if supported.mean() < 0.95:
        raise ValueError("Insufficient angular coverage")
    change = np.clip(np.median(np.stack(samples), axis=0) / radius - 1, -0.05, 0.05)
    change[~supported] = 0
    if smooth:
        # Project onto spherical harmonics through degree two. This keeps broad
        # size, center and aspect changes without aliasing nearest-ray jumps.
        x, y, z = directions.T
        basis = np.column_stack(
            (np.ones_like(x), x, y, z, x * y, y * z, z * x, x**2 - y**2, 3 * z**2 - 1)
        )
        weights = np.linalg.lstsq(basis, change, rcond=None)[0]
        change = basis @ weights
        change *= 0.05 / max(0.05, float(np.abs(change).max()))
    return anchor + directions * (radius * change)[:, None]
