"""Optional ray-depth refinement for a sphere supported by a handled vessel."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState

Points = NDArray[np.float64]


@dataclass(frozen=True)
class Vessel:
    """Scaled canonical coordinates. The last axis points out of the opening."""

    axes: Points
    center: Points
    diameter: float
    height: float


def _samples(surface: Points) -> Points:
    x = np.asarray(surface, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 4096 or not np.isfinite(x).all():
        raise ValueError("expected at least 4096 finite XYZ area samples")
    if np.linalg.matrix_rank(x - x.mean(0)) < 3:
        raise ValueError("degenerate surface")
    return x


def _basis(x: Points) -> Points:
    return np.asarray(np.linalg.eigh(np.cov(x.T))[1][:, ::-1])


def fit_vessel(surface: Points) -> Vessel | None:
    """Test for a shallow round body and one narrow extension, in scene units."""
    x = _samples(surface)
    axes = _basis(x)
    along = x @ axes[:, 0]
    if np.median(along) < np.mean(along):
        axes[:, 0] *= -1
        along = -along
    diameter = float(np.ptp(x @ axes[:, 1]))
    tip = x[along < along.min() + 0.25 * np.ptp(along)]
    if (
        np.ptp(along) < 1.6 * diameter
        or not 3 <= len(tip) <= 0.12 * len(x)
        or np.ptp(tip @ axes[:, 1]) > 0.3 * diameter
    ):
        return None
    body = x[along > along.max() - diameter]
    if len(body) < 300:
        return None
    normal = _basis(body)[:, 2]
    if np.mean(body @ normal) < np.median(body @ normal):
        normal *= -1

    for step in range(3):
        axis = axes[:, 0] - normal * (normal @ axes[:, 0])
        if np.linalg.norm(axis) < 1e-6:
            return None
        axis /= np.linalg.norm(axis)
        basis = np.column_stack([axis, np.cross(normal, axis), normal])
        low, high = np.quantile(body @ basis, [0.002, 0.998], axis=0)
        center = basis @ ((low + high) / 2)
        if step == 2:
            break
        local = (x - center) @ basis
        floor = x[np.linalg.norm(local[:, :2], axis=1) < 0.36 * diameter]
        if len(floor) < 300:
            return None
        next_normal = _basis(floor)[:, 2]
        normal = next_normal if next_normal @ normal >= 0 else -next_normal

    size = high - low
    if (
        min(size) <= 0
        or size[2] > 0.6 * diameter
        or min(size[:2]) < 0.8 * max(size[:2])
    ):
        return None
    return Vessel(basis, center, float(size[:2].mean()), float(size[2]))


def fit_sphere(surface: Points) -> tuple[Points, float] | None:
    """Least squares center and radius in the scaled canonical frame."""
    x = _samples(surface)
    fit, _, rank, _ = np.linalg.lstsq(
        np.c_[2 * x, np.ones(len(x))], (x * x).sum(1), rcond=None
    )
    origin = fit[:3]
    distances = np.linalg.norm(x - origin, axis=1)
    radius = float(distances.mean())
    if rank < 4 or radius <= 1e-12 or distances.std() >= 0.05 * radius:
        return None
    return origin, radius


def _solve(
    vessel: Vessel,
    radius: float,
    centers: Points,
    sphere: Points,
    axes: Points,
    indices: NDArray[np.int64],
) -> Points | None:
    from scipy.optimize import least_squares  # type: ignore[import-untyped]
    from scipy.sparse import diags, vstack  # type: ignore[import-untyped]

    # The unknown is a radial displacement measured in sphere radii.
    # A small wall allowance keeps the contact proxy inside the outer dimensions.
    ray = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    def contact(x: Points) -> tuple[Points, Points, Points]:
        moved = centers + ray * (x * radius)[:, None]
        offset = np.einsum("ni,nij->nj", sphere - moved, axes)
        gap = offset[:, 2] + 0.45 * vessel.height - radius
        side = np.linalg.norm(offset[:, :2], axis=1) + radius - 0.485 * vessel.diameter
        return moved, gap / radius, side / radius

    n = len(indices)
    zero = np.zeros(n)
    _, gap, edge = contact(zero)
    # A negative overhang is legitimate clearance, including at the center.
    plausible = (abs(gap) < 0.55) & (edge < 0.65)
    if np.mean(plausible) < 0.72:
        return None

    def residual(x: Points) -> Points:
        _, bottom, side = contact(x)
        rate = np.diff(x) / np.diff(indices)
        return np.asarray(
            np.r_[x / 0.45, bottom / 0.11, np.maximum(side, 0) / 0.085, rate / 0.15]
        )

    eye = diags(np.ones(n))
    chain = diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    jac = vstack([eye, eye, eye, chain]).tocsr()
    result = least_squares(
        residual, zero, jac_sparsity=jac, loss="soft_l1", max_nfev=45, ftol=1e-6
    )
    if (
        not result.success
        or not np.isfinite(result.x).all()
        or np.max(abs(result.x)) > 1.5
    ):
        return None
    moved, _, _ = contact(result.x)
    if np.any(moved[:, 2] <= 0):
        return None
    return moved


def refine_vessel_depth(
    vessel_surface: Points,
    sphere_surface: Points,
    vessel_poses: Mapping[int, PoseState],
    sphere_poses: Mapping[int, PoseState],
    world_from_camera: Mapping[int, Points],
) -> dict[int, PoseState]:
    """Return sparse vessel pose overrides for a candidate contact pair.

    Both surfaces must be area samples already multiplied by their track
    scales. Use a single camera stream with integer frame indices. Require
    sustained support, preserve the sphere, rotations and image centers, and
    never create a pose for an unsupported frame. Empty means no update.
    This prior assumes a single supported sphere, not free flight.
    """
    bowl = fit_vessel(vessel_surface)
    ball = fit_sphere(sphere_surface)
    if bowl is None or ball is None:
        return {}
    origin, radius = ball
    if not 0.2 < 2 * radius / bowl.diameter < 0.85 or not (
        0.55 < bowl.height / radius < 1.9
    ):
        return {}
    ids = sorted(vessel_poses.keys() & sphere_poses.keys() & world_from_camera.keys())
    if len(ids) < 20:
        return {}
    if ids[0] < 0 or not all(isinstance(i, (int, np.integer)) for i in ids):
        raise ValueError("expected nonnegative integer indices")
    cameras, centers, balls, bases = [], [], [], []
    for i in ids:
        t = np.asarray(world_from_camera[i], dtype=float)
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(t[:3, :3]) <= 0
        ):
            raise ValueError("expected proper world_from_camera")
        cam = t[:3, :3]
        p, q = vessel_poses[i], sphere_poses[i]
        rotation = cam.T @ p.rotation
        center = rotation @ bowl.center + (p.translation - t[:3, 3]) @ cam
        axes = rotation @ bowl.axes
        sphere = q.rotation @ origin + q.translation
        offset = (sphere - p.translation) @ p.rotation - bowl.center
        ball_center = center + axes @ (offset @ bowl.axes)
        if center[2] <= 0 or ball_center[2] <= radius:
            return {}
        cameras.append(cam)
        centers.append(center)
        balls.append(ball_center)
        bases.append(axes)
    updated = _solve(
        bowl,
        radius,
        np.array(centers),
        np.array(balls),
        np.array(bases),
        np.array(ids, dtype=np.int64),
    )
    if updated is None:
        return {}
    return {
        i: PoseState(
            vessel_poses[i].rotation,
            vessel_poses[i].translation + cameras[j] @ (updated[j] - centers[j]),
        )
        for j, i in enumerate(ids)
    }
