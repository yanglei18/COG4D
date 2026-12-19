"""Optional fallback for tracked observations with no supported 3D matches."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def coherent_depth_support(
    owned: NDArray[np.bool_],
    depth: NDArray[np.floating],
    world: NDArray[np.floating],
    confidence: NDArray[np.floating],
    *,
    min_support: int,
) -> NDArray[np.bool_] | None:
    """Gate depth outliers within one instance, preserving original weights.

    Only use on a failed observation with an existing tracked mask and a
    completed mesh. Depth is positive camera Z. The output is for matching
    alone and must never replace the static reconstruction validity mask.
    """
    if owned.ndim != 2 or owned.dtype != np.bool_:
        raise ValueError("owned must be a boolean image")
    if (
        depth.shape != owned.shape
        or confidence.shape != owned.shape
        or world.shape != (*owned.shape, 3)
    ):
        raise ValueError("expected aligned depth, XYZ and confidence images")
    if type(min_support) is not int or min_support < 3:
        raise ValueError("min_support must be an integer of at least three")
    rows, cols = np.nonzero(owned)
    z = depth[rows, cols].astype(np.float64)
    c = confidence[rows, cols]
    valid = (
        np.isfinite(z)
        & (z > 0)
        & np.isfinite(c)
        & (c > 0)
        & (c <= 1)
        & np.isfinite(world[rows, cols]).all(axis=1)
    )
    if np.count_nonzero(valid) < min_support:
        return None
    z = z[valid]
    center = float(np.median(z))
    residual = np.abs(z - center)
    mad = float(np.median(residual))
    keep = residual <= max(3.0 * 1.4826 * mad, 0.02 * center)
    if np.count_nonzero(keep) < min_support:
        return None
    support = np.zeros_like(owned)
    support[rows[valid][keep], cols[valid][keep]] = True
    return support
