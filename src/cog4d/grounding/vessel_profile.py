"""Optional single-camera correction of a shallow vessel's body proportions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from cog4d.grounding.handle_refinement import Observation, Points, _rotation

_ANGLES = np.arange(64) * (np.pi / 32)
_DIRS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


@dataclass(frozen=True)
class VesselProfile:
    """Factors around the middle of the body, validated on separate frame blocks."""

    radius: float
    height: float
    train: int
    validation: int
    wins: int
    before: float
    after: float

    def deform(self, local: Points) -> Points:
        """Input and output are vessel coordinates in units of the initial radius."""
        xyz = _xyz(local)
        # Smooth transition over the attachment. Keep the distal handle fixed.
        t = np.clip((xyz[:, :1] + 1.55) / 0.50, 0.0, 1.0)
        taper = t * t * (3 - 2 * t)
        delta = np.array([self.radius, self.radius, self.height]) - 1
        return np.asarray(xyz + taper * delta * xyz)


@dataclass(frozen=True)
class _Support:
    index: int
    rotation: Points
    center: Points
    directions: Points
    bound: Points
    residual: Points


def _xyz(x: Points) -> Points:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("expected finite XYZ coordinates")
    return a


def _project(x: Points) -> Points:
    return np.asarray(x[:, :2] / x[:, 2:])


def _support(hull: Points, view: Observation) -> _Support | None:
    i, rot, center, rays = view
    if not _rotation(rot) or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("invalid vessel camera transform")
    if len(_xyz(rays)) < 256 or center[2] <= 2 or np.any(rays[:, 2] <= 0):
        return None
    # Identify the projected handle and remove its end from the contour.
    mid = center[:2] / center[2]
    tip = center - rot[:, 0]
    axis = tip[:2] / tip[2] - mid
    length = np.linalg.norm(axis)
    if length * center[2] < 0.2:
        return None
    axis = axis / length
    pixels = _project(rays)
    body = pixels[((pixels - mid) @ axis) * center[2] < 1.04]
    if len(body) < 256:
        return None
    bound = (body @ _DIRS.T).max(0)
    initial = (_project(hull @ rot.T + center) @ _DIRS.T).max(0)
    keep = (np.abs(_DIRS @ axis) < 0.78) & (np.abs(initial - bound) * center[2] < 0.25)
    if keep.sum() < 16:
        return None
    dirs = _DIRS[keep]
    # Project off the two columns that can be explained by an image translation.
    residual = np.eye(len(dirs)) - dirs @ np.linalg.pinv(dirs)
    return _Support(i, rot, center, dirs, bound[keep], residual)


def _linearize(hull: Points, view: _Support) -> tuple[Points, Points]:
    planes = np.column_stack((view.directions, -view.bound))
    local = planes @ view.rotation
    hits = hull[(hull @ local.T).argmax(0)] * local
    jac = np.column_stack((hits[:, :2].sum(1), hits[:, 2]))
    error = hits.sum(1) + planes @ view.center
    return view.residual @ jac, view.residual @ error


def _loss(hull: Points, view: _Support) -> float:
    proj = _project(hull @ view.rotation.T + view.center)
    gap = (proj @ view.directions.T).max(0) - view.bound
    return float(np.median(np.abs(view.residual @ gap)) * view.center[2])


def fit_vessel_profile(
    local_surface: Points, observations: Iterable[Observation]
) -> VesselProfile | None:
    """Estimate a shared radial and axial correction from silhouettes.

    Use area samples in the vessel coordinates specified by refine_handle.
    Pass only observed frames, excluding completion views. No shape update is
    returned on insufficient coverage or inconclusive validation. The caller
    should verify mesh face orientations after converting back to mesh units.
    """
    from scipy.optimize import least_squares  # type: ignore[import-untyped]
    from scipy.spatial import ConvexHull, QhullError  # type: ignore[import-untyped]

    xyz = _xyz(local_surface)
    r = np.linalg.norm(xyz[:, :2], axis=1)
    body = xyz[(xyz[:, 0] > -0.98) & (r < 1.06) & (np.abs(xyz[:, 2]) < 0.7)]
    if len(body) < 512 or np.ptp(body, axis=0).min() < 0.04:
        return None
    try:
        hull = body[ConvexHull(body).vertices]
    except QhullError:
        return None

    train: list[_Support] = []
    held: list[_Support] = []
    last = -1
    for view in observations:
        i = view[0]
        if not isinstance(i, (int, np.integer)) or i <= last:
            raise ValueError("expected increasing nonnegative frame indices")
        last = i
        sample = _support(hull, view)
        if sample is not None:
            (held if (i // 10) % 3 == 1 else train).append(sample)
    if min(len(train), len(held)) < 10 or len(train) + len(held) < 40:
        return None
    a, b = zip(*(_linearize(hull, frame) for frame in train), strict=True)
    jac, error = np.vstack(a), np.concatenate(b)
    if np.linalg.svd(jac, compute_uv=False)[-1] < 0.1:
        return None

    def residual(delta: Points) -> Points:
        return np.concatenate(((jac @ delta + error) / 0.025, delta / [0.04, 0.12]))

    result = least_squares(
        residual, np.zeros(2), bounds=([-0.12, -0.35], [0.12, 0.35]), loss="soft_l1"
    )
    if not result.success or not np.isfinite(result.x).all():
        return None
    radius, height = 1 + result.x
    updated = hull * [radius, radius, height]
    old = np.array([_loss(hull, v) for v in held])
    new = np.array([_loss(updated, v) for v in held])
    before, after = float(np.median(old)), float(np.median(new))
    wins = int((new < old).sum())
    if before < 1e-6 or after >= 0.95 * before or wins < 0.6 * len(held):
        return None
    return VesselProfile(
        float(radius), float(height), len(train), len(held), wins, before, after
    )
