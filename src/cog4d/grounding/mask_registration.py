"""Optional offline registration of completed meshes to owned mask pointmaps.

Inputs are camera-local XYZ, positive Z forward. Requires scipy (evaluation
extra). Results are pose proposals, independent of correspondence manifests.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]


@dataclass(frozen=True)
class MaskPose:
    rotation: Points
    translation: Points
    median_error: float


def _sample(x: Points, n: int) -> Points:
    if len(x) <= n:
        return x
    return x[np.random.default_rng(0).choice(len(x), n, replace=False)]


def _axes(x: Points) -> tuple[Points, Points, Points]:
    axes = np.linalg.eigh(np.cov(x.T))[1][:, ::-1]
    axes[:, -1] *= np.linalg.det(axes)
    low, high = np.quantile(x @ axes, [0.01, 0.99], axis=0)
    return axes, (low + high) @ axes.T / 2, high - low


def _support(x: Points) -> Points | None:
    x = x[np.isfinite(x).all(axis=1) & (x[:, 2] > 0)]
    if len(x) < 200:
        return None
    x = _sample(x, 4096)
    depth = np.median(x[:, 2])
    deviation = np.abs(x[:, 2] - depth)
    keep = deviation <= max(4 * np.median(deviation), depth * 0.01)
    if keep.sum() < max(200, 0.75 * len(x)):
        return None
    x = x[keep]
    extent = _axes(x)[2]
    if extent[0] <= 0 or extent[1] < 0.05 * extent[0]:
        return None
    return x


def register_mask_track(
    vertices: Points, frames: list[Points]
) -> tuple[float, list[MaskPose | None]] | None:
    """Estimate one scale and camera-local rigid poses. No gap interpolation.

    Intended for under-supported tracks with dense masks and usable depth.
    Rotation of nearly symmetric shapes is ambiguous and held fixed.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if not np.isfinite(vertices).all() or len(vertices) < 3:
        raise ValueError("invalid mesh vertices")
    mesh = _sample(vertices, 16384)
    axes, origin, extent = _axes(mesh)
    if extent[0] <= 0 or extent[1] <= 0:
        raise ValueError("degenerate mesh")
    symmetric = extent.min() > 0.8 * extent.max()
    support = [_support(x) for x in frames]
    spans = [_axes(x)[2][0] for x in support if x is not None]
    if len(spans) < 3:
        return None
    span = float(np.median(spans))
    scale = float(span / extent[0])
    mesh = (mesh - origin) * scale
    tree = cKDTree(mesh)
    poses: list[MaskPose | None] = []
    previous: Points | None = None
    for cloud in support:
        best = None
        best_cost = float("inf")
        if cloud is not None:
            basis, center, size = _axes(cloud)
            if 0.7 * span <= size[0] <= 1.3 * span:
                target = _sample(cloud, 768)
                rotations = [
                    basis @ np.diag(signs) @ axes.T
                    for signs in ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1))
                ]
                if symmetric:
                    rotations = [np.eye(3)]
                    center = np.median(cloud, axis=0)
                    center += center / np.linalg.norm(center) * span / 3
                elif previous is not None:
                    rotations.append(previous)
                for rotation in rotations:
                    translation = center.copy()
                    for _ in range(8):
                        d, idx = tree.query((target - translation) @ rotation)
                        good = d <= np.quantile(d, 0.8)
                        src, dst = mesh[idx[good]], target[good]
                        if not symmetric:
                            u, _, vt = np.linalg.svd(
                                (dst - dst.mean(0)).T @ (src - src.mean(0))
                            )
                            u[:, -1] *= np.linalg.det(u @ vt)
                            rotation = u @ vt
                        translation = (dst - src @ rotation.T).mean(0)
                    err = float(
                        np.median(tree.query((target - translation) @ rotation)[0])
                    )
                    cost = err / span
                    if previous is not None:
                        cost += 0.01 * float(np.linalg.norm(rotation - previous))
                    if cost < best_cost and err <= 0.08 * span:
                        best_cost = cost
                        best = MaskPose(
                            rotation, translation - scale * rotation @ origin, err
                        )
        poses.append(best)
        previous = None if best is None else best.rotation
    return scale, poses
