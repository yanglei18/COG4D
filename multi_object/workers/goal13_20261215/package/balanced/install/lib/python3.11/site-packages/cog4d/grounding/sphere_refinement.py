"""Optional shared-radius and center refinement for nearly spherical meshes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState

Points = NDArray[np.float64]


@dataclass(frozen=True)
class SphereFrame:
    """Camera XYZ, world transform, and camera XYZ rays through silhouette edges."""

    camera_points: Points
    world_from_camera: Points
    contour_rays: Points


@dataclass(frozen=True)
class SphereRefinement:
    """Apply shared_scale to all returned poses. Rejected tracks return no poses."""

    factor: float
    shared_scale: float
    poses: dict[int, PoseState]
    updated_centers: tuple[int, ...]


@dataclass(frozen=True)
class _Estimate:
    camera_rotation: Points
    center: Points
    unit_center: Points
    radius: float


def _forward(x: Points) -> Points:
    xyz = np.asarray(x, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected camera XYZ")
    return xyz[np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)]


def _estimate(
    frame: SphereFrame, pose: PoseState, origin: Points, radius: float
) -> _Estimate | None:
    from scipy.optimize import least_squares  # type: ignore[import-untyped]

    cam = np.asarray(frame.world_from_camera, dtype=float)
    if (
        cam.shape != (4, 4)
        or not np.isfinite(cam).all()
        or not np.allclose(cam[3], [0, 0, 0, 1])
        or not np.allclose(cam[:3, :3].T @ cam[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(cam[:3, :3]) <= 0
    ):
        raise ValueError("expected proper world_from_camera")
    points = _forward(frame.camera_points)
    rays = _forward(frame.contour_rays)
    if len(points) < 256 or len(rays) < 12:
        return None
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    if np.linalg.matrix_rank(rays) < 3 or np.linalg.matrix_rank(points) < 3:
        return None
    rot = cam[:3, :3]
    center = (rot.T @ pose.rotation) @ origin + (pose.translation - cam[:3, 3]) @ rot
    if center[2] <= radius:
        return None

    # At tangency, the distance to a contour ray equals one radius.
    def residual(c: Points) -> Points:
        return np.asarray(np.linalg.norm(np.cross(rays, c), axis=1) - 1)

    unit = center / radius
    for scale in (0.12, 0.032):
        unit = least_squares(
            residual, unit, loss="cauchy", f_scale=scale, max_nfev=32
        ).x
    if (
        unit[2] <= 1
        or np.mean(abs(residual(unit)) < 0.055) < 0.48
        or np.linalg.norm(unit * radius - center) > 0.35 * np.linalg.norm(center)
    ):
        return None
    # First intersection only. Exclude grazing rays with ill-conditioned depth.
    distance = np.linalg.norm(points, axis=1)
    directions = points / distance[:, None]
    d = np.linalg.norm(np.cross(directions, unit), axis=1)
    ok = d < 0.85
    if ok.sum() < 128:
        return None
    front = directions[ok] @ unit - np.sqrt(1 - d[ok] ** 2)
    measured = float(np.median(distance[ok] / front))
    if not 0.70 * radius < measured < 1.35 * radius:
        return None
    return _Estimate(rot, center, unit, measured)


def refine_sphere_track(
    surface: Points,
    initial_scale: float,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, SphereFrame],
    *,
    adaptive: bool = False,
) -> SphereRefinement:
    """Estimate one radius and per-frame centers from a single camera.

    Use unscaled area samples, world poses and camera points in scene units.
    Supply forward rays through the contour pixel centers, with arbitrary length.
    At least 20 frames and 60% coverage are needed. On acceptance all existing
    poses are returned with unchanged rotation. Unsupported frames retain their
    world sphere center via a translation correction for the new scale.
    With adaptive=True, give more weight to a rigid-radius estimate when
    the temporal radius scatter exceeds the offset from the existing radius.
    """
    v = np.asarray(surface, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4096 or not np.isfinite(v).all():
        raise ValueError("expected at least 4096 finite canonical surface samples")
    if not np.isfinite(initial_scale) or initial_scale <= 0:
        raise ValueError("expected positive finite scale")
    if not set(frames).issubset(poses) or any(i < 0 for i in poses):
        raise ValueError("expected nonnegative frame indices with existing poses")
    x = v * initial_scale
    fit, _, rank, _ = np.linalg.lstsq(
        np.c_[2 * x, np.ones(len(x))], (x * x).sum(1), rcond=None
    )
    origin = fit[:3]
    radii = np.linalg.norm(x - origin, axis=1)
    radius = float(radii.mean())
    if rank < 4 or radius <= 1e-12:
        raise ValueError("degenerate surface")
    rejected = SphereRefinement(1.0, initial_scale, {}, ())
    if radii.std() / radius >= 0.05:
        return rejected
    estimates = {}
    for i in sorted(frames):
        estimate = _estimate(frames[i], poses[i], origin, radius)
        if estimate is not None:
            estimates[i] = estimate
    if len(estimates) < max(20, 0.6 * len(poses)):
        return rejected
    measured = np.array([e.radius for e in estimates.values()])
    shared = float(np.median(measured))
    factor = shared / radius
    mad = float(np.median(abs(measured - shared)) / shared)
    if mad > 0.08 or not 0.8 < factor < 1.2:
        return rejected

    weight = 1.0
    if adaptive:
        scatter = 1.4826 * mad
        bias = abs(np.log(factor))
        weight = float(scatter**2 / (scatter**2 + bias**2 + 1e-12))
        factor = 1.0 + weight * (factor - 1.0)

    result = {}
    updated = []
    for i, pose in sorted(poses.items()):
        offset = pose.rotation @ origin
        shift = pose.translation + (1 - factor) * offset
        if i in estimates:
            e = estimates[i]
            correction = np.clip(e.radius - shared, -0.06 * shared, 0.06 * shared)
            center = e.unit_center * (
                shared if adaptive else shared + 0.55 * correction
            )
            delta = weight * (e.camera_rotation @ (center - e.center))
            if np.linalg.norm(delta) <= 1.5 * shared:
                shift += delta
                updated.append(i)
        result[i] = PoseState(pose.rotation, shift)
    return SphereRefinement(factor, initial_scale * factor, result, tuple(updated))
