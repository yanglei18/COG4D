"""Estimate the reach and elevation of a single radial grip from silhouettes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.consensus import Points
from cog4d.completion.vessel_correction import (
    VesselCorrection,
    VesselObservation,
    correct_vessel,
)


@dataclass(frozen=True)
class HandleCorrection:
    """Use initial_vertices for matching, then vertices for the final shape.

    Tip dimensions and held-out errors are expressed in fitted rim radii.
    """

    vertices: Points
    elevation: float
    reach: float
    held_errors: tuple[float, float, float]
    refined: bool
    initial_vertices: Points


@dataclass(frozen=True, slots=True)
class HandledVessel:
    """A validated shell with an optional grip correction."""

    shell: VesselCorrection
    handle: HandleCorrection | None

    @property
    def matching_vertices(self) -> Points:
        return (
            self.shell.vertices if self.handle is None else self.handle.initial_vertices
        )

    @property
    def final_vertices(self) -> Points:
        return self.shell.vertices if self.handle is None else self.handle.vertices

    @property
    def shape_changed(self) -> bool:
        """Whether the geometry changed after correspondence generation."""
        return self.handle is not None and self.handle.refined


def correct_handled_vessel(
    vertices: Points,
    faces: NDArray[np.int64],
    observations: Iterable[VesselObservation],
    rays: Mapping[int, Points],
    *,
    seed: int = 0,
    excluded: Iterable[int] = (),
) -> HandledVessel | None:
    """Check geometry before consuming potentially expensive input images.

    For streaming observations, populate rays in the same generator before
    yielding a view. A rejected grip leaves the accepted shell intact.
    """
    measured: list[VesselObservation] = []

    def collect() -> Iterable[VesselObservation]:
        for observation in observations:
            measured.append(observation)
            yield observation

    shell = correct_vessel(vertices, faces, collect(), seed=seed, excluded=excluded)
    if shell is None:
        return None
    handle = correct_handle(shell, faces, measured, rays)
    return HandledVessel(shell, handle)


def _shaft(q: Points) -> tuple[float, float, float] | None:
    # x points away from the grip, z into the vessel.
    x, y, z = q.T
    r = np.hypot(x, y)
    end = float(r.max())
    length = end - 1
    if length < 0.5:
        return None
    u = (-x - 1) / length
    shaft = (u > 0.25) & (u < 0.75)
    if shaft.sum() < 20:
        return None
    # Reject multiple protrusions, broad flanges and isolated far outliers.
    outside = r > 1 + 0.25 * length
    if np.any(u[outside] < 0) or np.max(abs(y[outside])) > 0.25 * length:
        return None
    if np.any(np.histogram(u, bins=8, range=(0, 1))[0] == 0):
        return None
    width = float(np.ptp(np.percentile(y[shaft], [2, 98])))
    if not 0 < width < 0.25 * length:
        return None
    cap = r > end - min(0.03, 0.2 * width)
    if cap.sum() < 3:
        return None
    return end, -float(np.median(z[cap])), width


@dataclass(frozen=True)
class _Section:
    rays: Points
    dot: Points
    center: Points
    normal: Points

    def radius(self, height: float) -> float:
        depth = (self.center @ self.normal + height) / self.dot
        d = self.rays * depth[:, None] - self.center - height * self.normal
        return float(np.percentile(np.linalg.norm(d, axis=1), 99.7))


def _section(obs: VesselObservation, rays: Points) -> _Section | None:
    if rays.ndim != 2 or rays.shape[1] != 3 or len(rays) < 64:
        return None
    normal = np.asarray(obs.normal, dtype=float)
    center = np.asarray(obs.center, dtype=float)
    if normal.shape != (3,) or center.shape != (3,):
        return None
    if not np.isfinite(obs.radius) or obs.radius <= 0 or not np.isfinite(center).all():
        return None
    if not np.isclose(np.linalg.norm(normal), 1) or not np.isfinite(rays).all():
        return None
    center = center / obs.radius
    dot = rays @ normal
    if np.any(rays[:, 2] <= 0) or np.any(dot >= -0.05 * rays[:, 2]):
        return None
    if center @ normal >= 0:
        return None
    return _Section(rays, dot, center, normal)


def _errors(views: list[_Section], height: float, reach: float) -> Points:
    return np.array([view.radius(height) - reach for view in views])


def _improves(new: Points, old: Points) -> bool:
    return bool(
        np.median(abs(new)) < np.median(abs(old))
        and np.mean(abs(new)) < np.mean(abs(old))
    )


def _joint_fit(
    views: list[_Section], height: float, reach: float, width: float
) -> tuple[float, float] | None:
    from scipy.optimize import least_squares  # type: ignore[import-untyped]

    def residual(params: Points) -> Points:
        return _errors(views, params[0], params[1])

    # Repeated views cannot distinguish height changes from changes in reach.
    slope = (
        _errors(views, height + 0.01, reach) - _errors(views, height, reach)
    ) / 0.01
    if np.std(slope) < 0.03:
        return None
    start = np.array([height, reach])
    # Use rim radii for height and a relative reach bound. Decline unusual
    # inclinations rather than pulling them into the search interval.
    if not -0.2 < height < 0.4:
        return None
    fit = least_squares(
        residual,
        start,
        bounds=([-0.2, 0.8 * reach], [0.4, 1.2 * reach]),
        loss="soft_l1",
        f_scale=0.015,
    )
    if (
        not fit.success
        or np.any(fit.active_mask)
        or np.max(abs(fit.x - start)) >= width
    ):
        return None
    return float(fit.x[0]), float(fit.x[1])


def _weight(x: Points, end: float) -> Points:
    # Preserve the attachment and terminal cap, distributing strain along the shaft.
    # Reserve slightly more room for the flared joint than for the cap.
    # Lengths are in rim radii. Short grips reserve at most a fifth at each end.
    joint = min(0.24, 0.2 * (end - 1))
    cap = min(0.20, 0.2 * (end - 1))
    t = np.clip((-x - (1 + joint)) / (end - (1 + joint + cap)), 0, 1)
    return t * t * (3 - 2 * t)


def correct_handle(
    vessel: VesselCorrection,
    faces: NDArray[np.int64],
    observations: Iterable[VesselObservation],
    rays: Mapping[int, Points],
) -> HandleCorrection | None:
    """Use camera-space contour rays keyed by the same frame IDs as the rim fit.

    Fit reach at the measured tip height, then optionally fit both parameters.
    The disjoint validation views must support each edit. None leaves the vessel
    unchanged. Faces and vertex order are preserved.
    """
    q = vessel.local(vessel.vertices)
    if not len(q) or not np.isfinite(q).all() or not len(faces):
        return None
    if faces.shape[1:] != (3,) or faces.min() < 0 or faces.max() >= len(q):
        return None
    shaft = _shaft(q)
    if shaft is None:
        return None
    end, height, width = shaft
    indices = set(vessel.train + vessel.held)
    if len(indices) != len(vessel.train) + len(vessel.held):
        return None
    sections = {}
    for obs in observations:
        if obs.index in indices and obs.index in rays:
            if obs.index in sections:
                return None
            view = _section(obs, rays[obs.index])
            if view is not None:
                sections[obs.index] = view
    train = [sections[i] for i in vessel.train if i in sections]
    held = [sections[i] for i in vessel.held if i in sections]
    if len(train) < 6 or len(held) < 4:
        return None
    target = float(np.median(_errors(train, height, 0)))
    if abs(target - end) > 0.25 * (end - 1):
        return None
    original = _errors(held, height, end)
    baseline = _errors(held, height, target)
    joint = _joint_fit(train, height, target, width)
    proposed = _errors(held, *joint) if joint is not None else baseline
    moved = q.copy()
    x = q[:, 0] if vessel.grip_x is None else vessel.grip_x
    if x.shape != (len(q),) or not np.isfinite(x).all():
        return None
    moved[:, 0] += (end - target) * _weight(x, end)
    initial_vertices = vessel.world(moved)
    refined = joint is not None and _improves(proposed, baseline)
    if joint is not None and refined:
        elevation, reach = joint
        # The second pass must see the same coordinates as the mesh renderer.
        rendered = vessel.local(initial_vertices.astype(np.float32).astype(float))
        weight = _weight(
            rendered[:, 0], float(np.linalg.norm(rendered[:, :2], axis=1).max())
        )
        moved[:, 0] += (target - reach) * weight
        moved[:, 2] += (height - elevation) * weight
    else:
        elevation, reach = height, target
    final = proposed if refined else baseline
    error = float(np.median(abs(final)))
    if not _improves(final, original) or error > 0.05 * reach:
        return None
    vertices = vessel.world(moved)

    def normals(v: Points) -> Points:
        a, b, c = v[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    old = normals(vessel.vertices)
    new = normals(vertices)
    for edited in (normals(initial_vertices), new):
        if not np.isfinite(edited).all() or np.any(
            np.sum(old * edited, axis=1) <= 0.5 * np.sum(old * old, axis=1)
        ):
            return None
    errors = float(np.median(abs(original))), float(np.median(abs(baseline))), error
    return HandleCorrection(
        vertices, elevation, reach, errors, refined, initial_vertices
    )
