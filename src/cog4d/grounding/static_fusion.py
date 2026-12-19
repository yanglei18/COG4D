"""Fixed-camera background fusion from two predictions of the same RGB frame."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def backproject_depth(
    depth: NDArray[np.float32], intrinsics: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Use normalized image coordinates and pixel centers, as in MoGe-2."""
    if depth.ndim != 2 or not depth.size:
        raise ValueError("Expected a nonempty depth image")
    if (
        intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
        or intrinsics[0, 0] <= 0
        or intrinsics[1, 1] <= 0
        or not np.array_equal(intrinsics[2], [0, 0, 1])
        or np.linalg.det(intrinsics) <= 0
    ):
        raise ValueError("Invalid normalized camera intrinsics")
    h, w = depth.shape
    row, col = np.indices((h, w), dtype=np.float32)
    uv = np.stack(((col + 0.5) / w, (row + 0.5) / h, np.ones_like(depth)), axis=-1)
    rays = uv @ np.linalg.inv(intrinsics).T
    return np.asarray(rays * depth[..., None], dtype=np.float32)


def fuse_background(
    local: NDArray[np.float32],
    auxiliary: NDArray[np.float32],
    selected: NDArray[np.bool_],
    world_from_camera: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Use the primary mask, equal log-depth weights and mean ray directions.

    Both maps must use the same image grid, positive camera Z and camera axes.
    Missing auxiliary rays retain the primary prediction. Estimate one depth
    ratio on background pixels only, keeping the scene in the primary units.
    """
    if (
        local.ndim != 3
        or local.shape[-1] != 3
        or auxiliary.shape != local.shape
        or selected.shape != local.shape[:2]
        or selected.dtype != bool
    ):
        raise ValueError("Expected two aligned XYZ maps and a boolean selection")
    a = world_from_camera
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1])
        or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(a[:3, :3]) <= 0
    ):
        raise ValueError("Expected a rigid camera transform")
    primary = local[selected]
    secondary = auxiliary[selected]
    if len(primary) < 3 or not np.isfinite(primary).all() or np.any(primary[:, 2] <= 0):
        raise ValueError("Invalid selected background points")
    shared = np.isfinite(secondary).all(axis=1) & (secondary[:, 2] > 0)
    if shared.sum() <= 0.9 * len(primary):
        raise ValueError("Insufficient shared background support")
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        scale = np.median(primary[shared, 2] / secondary[shared, 2])
        u = primary[shared]
        v = secondary[shared] * scale
        # Each summand has Z = sqrt(u_z * v_z).
        mix = np.sqrt(v[:, 2:] / u[:, 2:])
        primary[shared] = (u * mix + v / mix) * 0.5
        world = primary @ a[:3, :3].T + a[:3, 3]
    if not np.isfinite(world).all():
        raise ValueError("Nonfinite fused point")
    return np.asarray(world, dtype=np.float64), float(scale)


def fused_background_mask(
    selected: NDArray[np.bool_],
    confidence: NDArray[np.float32],
    minimum: float,
) -> NDArray[np.bool_]:
    """Index both fused XYZ and colors in selected-pixel raster order."""
    if not 0 <= minimum < 1:
        raise ValueError("Minimum confidence must be in [0, 1)")
    if (
        selected.ndim != 2
        or selected.dtype != bool
        or confidence.shape != selected.shape
    ):
        raise ValueError("Expected aligned confidence and mask")
    values = confidence[selected]
    return np.isfinite(values) & (values > minimum) & (values <= 1)


def filter_fused_background(
    cloud: NDArray[np.float64],
    selected: NDArray[np.bool_],
    confidence: NDArray[np.float32],
    minimum: float,
) -> NDArray[np.float64]:
    """Filter primary rays in raster order, keeping the full fusion scale."""
    keep = fused_background_mask(selected, confidence, minimum)
    if cloud.shape != (len(keep), 3):
        raise ValueError("Expected aligned confidence, mask and fused points")
    return cloud[keep]
