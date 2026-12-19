"""Offline cross-camera depth checks for an object during reference construction.

These checks never alter the scoring catalog or a reconstruction. Caller
supplies the already associated object samples from each synchronized view.
All XYZ and translations use metres. Intrinsics are in pixel coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]


def project_other_views(
    clouds: Sequence[Points],
    world_from_camera: Points,
    target: int,
    intrinsics: Points,
    shape: tuple[int, int],
    pixels: NDArray[np.int64],
) -> Points:
    """Return the nearest positive camera Z per target pixel, or infinity.

    The target view never supplies points. No target depth is accepted as
    input, so a distant match cannot replace an incorrect foreground hit.
    Pixels are sorted, unique row-major indices. Intrinsics use integer pixel
    centers. Sampling rounds to the nearest pixel (ties to even).
    """
    height, width = shape
    if height <= 0 or width <= 0 or not 0 <= target < len(clouds) or len(clouds) < 2:
        raise ValueError("Invalid image size or target camera")
    if (
        pixels.ndim != 1
        or pixels.dtype.kind != "i"
        or np.any(pixels < 0)
        or np.any(pixels >= height * width)
        or np.any(pixels[1:] <= pixels[:-1])
    ):
        raise ValueError("Expected sorted unique in-bounds pixel indices")
    k = np.asarray(intrinsics, dtype=np.float64)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or k[0, 0] <= 0
        or k[1, 1] <= 0
        or not np.array_equal(k[2], [0, 0, 1])
        or k[0, 1] != 0
        or k[1, 0] != 0
    ):
        raise ValueError("Expected a pinhole camera without skew")
    poses = np.asarray(world_from_camera, dtype=np.float64)
    if (
        poses.shape != (len(clouds), 4, 4)
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("Expected one camera transform per view")
    rotations = poses[:, :3, :3]
    if not np.allclose(
        rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5
    ) or np.any(np.linalg.det(rotations) <= 0):
        raise ValueError("Expected proper rigid transforms")

    z = np.full(len(pixels), np.inf, dtype=np.float64)
    camera_from_world = np.linalg.inv(poses[target])
    for index, cloud in enumerate(clouds):
        if index == target:
            continue
        points = np.asarray(cloud, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite camera-local XYZ samples")
        transform = camera_from_world @ poses[index]
        projected = points[points[:, 2] > 0] @ transform[:3, :3].T + transform[:3, 3]
        x, y, d = projected[projected[:, 2] > 0].T
        if not len(d) or not len(pixels):
            continue
        with np.errstate(over="ignore"):
            u = np.rint(x / d * k[0, 0] + k[0, 2])
            v = np.rint(y / d * k[1, 1] + k[1, 2])
        inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
        keys = v[inside].astype(np.int64) * width + u[inside].astype(np.int64)
        loc = np.minimum(np.searchsorted(pixels, keys), len(pixels) - 1)
        keep = pixels[loc] == keys
        np.minimum.at(z, loc[keep], d[inside][keep])
    return z
