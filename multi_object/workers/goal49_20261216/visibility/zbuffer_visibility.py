"""Optional per-frame diagnostic on already aligned mesh samples.

All depths are optical-axis Z in metres. No reference distances or match
thresholds enter the visibility decision. Unknown pixels keep the prediction.
"""
from __future__ import annotations

import numpy as np


def zbuffer_support(
    inside: np.ndarray,
    sample_z: np.ndarray,
    mesh_z: np.ndarray,
    other_z: np.ndarray,
    *,
    self_margin_m: float = 0.003,
    other_margin_m: float = 0.010,
) -> tuple[np.ndarray, np.ndarray]:
    """Return self-visible and scene-visible masks across simultaneous views.

    Inputs have shape (number of views, number of samples). Pass the closest
    rasterized triangle depth in mesh_z. Supply other_z only for reliable
    measurements on *different* objects, with zero or NaN elsewhere. Missing
    depth and background do not establish occlusion. A sample in front of
    the observed scene must remain eligible, even when outside its mask.
    """
    inside = np.asarray(inside)
    sample, mesh, other = (
        np.asarray(z, dtype=np.float64) for z in (sample_z, mesh_z, other_z)
    )
    if inside.ndim != 2 or not len(inside) or inside.dtype != np.bool_:
        raise ValueError("inside must be a boolean (views, samples) array with views")
    if not all(z.shape == inside.shape for z in (sample, mesh, other)):
        raise ValueError("ray arrays must have matching shapes")
    if not np.all(np.isfinite(sample[inside]) & (sample[inside] > 0)):
        raise ValueError("projected samples need positive finite camera depth")
    for margin in (self_margin_m, other_margin_m):
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("occlusion margins must be finite and nonnegative")
    hidden = np.isfinite(mesh) & (mesh > 0) & (mesh + self_margin_m < sample)
    blocked = np.isfinite(other) & (other > 0) & (other + other_margin_m < sample)
    visible = inside & ~hidden
    return visible.any(axis=0), (visible & ~blocked).any(axis=0)
