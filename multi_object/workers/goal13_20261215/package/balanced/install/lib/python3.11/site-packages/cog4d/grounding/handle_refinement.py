"""Optional distal handle deformation from single-camera silhouette profiles."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]
Observation = tuple[int, Points, Points, Points]


@dataclass(frozen=True)
class HandleRefinement:
    """Replacement vertices, transverse scales and offset in body radii.

    Held errors are linearized predictions, with columns for width before/after
    followed by position before/after. They do not drive the optimization.
    """

    vertices: Points
    scales: Points
    offset: Points
    frames: int
    held_errors: Points


def _rotation(r: Points) -> bool:
    return bool(
        r.shape == (3, 3)
        and np.isfinite(r).all()
        and np.allclose(r.T @ r, np.eye(3), atol=1e-4)
        and np.linalg.det(r) > 0
    )


def _profile(points: Points, end: float) -> Points | None:
    sections = []
    for step in (0.1, 0.2, 0.3, 0.4):
        strip = points[np.abs(points[:, 0] - end + step) < 0.045, 1]
        if len(strip) >= 5:
            lo, hi = np.quantile(strip, [0.02, 0.98])
            if hi - lo >= 0.05:
                sections.append([(lo + hi) * 0.5, hi - lo])
    return np.asarray(np.median(sections, axis=0)) if len(sections) >= 2 else None


def _measure(
    tail: Points, base: Points, tip: float, view: Observation
) -> tuple[Points, Points] | None:
    _, rotation, center, rays = view
    if not _rotation(rotation) or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("expected a proper vessel rotation and camera center vector")
    if rays.ndim != 2 or rays.shape[1] != 3 or not np.isfinite(rays).all():
        raise ValueError("expected finite contour rays")
    xyz = tail @ rotation.T + center
    end = center[None, :] + np.r_[-tip, base] @ rotation.T
    x = center + rotation @ np.r_[-tip + 0.25, base]
    if min(center[2], end[0, 2], x[2], xyz[:, 2].min()) <= 1e-8:
        return None
    if len(rays) < 32 or np.any(rays[:, 2] <= 0):
        return None
    mid = center[:2] / center[2]
    direction = end[0, :2] / end[0, 2] - mid
    length = np.linalg.norm(direction)
    if length * center[2] < tip * 0.75:
        return None
    axes = np.column_stack([direction, [-direction[1], direction[0]]]) / length

    def local(a: Points) -> Points:
        return np.asarray((a[:, :2] / a[:, 2:] - mid) @ axes * center[2])

    pred, obs = local(xyz), local(rays)
    obs = obs[np.abs(obs[:, 1]) < 0.8]
    if len(obs) < 32:
        return None
    a, b = np.quantile(pred[:, 0], 0.997), np.quantile(obs[:, 0], 0.997)
    if a <= 0 or not 0.8 < b / a < 1.2:
        return None
    p, q = _profile(pred, a), _profile(obs, b)
    if p is None or q is None:
        return None
    # Jacobian of the normalized image coordinates near the distal grip.
    projection = np.column_stack([np.eye(2), -x[:2] / x[2]])
    jac = axes.T @ projection @ rotation * center[2] / x[2]
    return np.array([b - a, q[0] - p[0], p[1], q[1]]), jac


def _fit(
    jac: Points, y: Points, half: Points, train: NDArray[np.bool_]
) -> tuple[Points, Points, Points] | None:
    from scipy.optimize import least_squares  # type: ignore[import-untyped]

    # Elliptical support under independent scaling of the two transverse axes.
    weights = (jac[:, 1, 1:] * half) ** 2
    if (
        np.any(weights.sum(1) <= 1e-15)
        or np.linalg.matrix_rank(weights[train]) < 2
        or np.linalg.matrix_rank(jac[train].reshape(-1, 3)) < 3
    ):
        return None

    def width(k: Points) -> Points:
        return np.asarray(y[:, 2] * np.sqrt((weights @ (k * k)) / weights.sum(1)))

    def residual(k: Points) -> Points:
        return np.asarray(np.r_[(width(k) - y[:, 3])[train] / 0.018, (k - 1) / 0.12])

    def error(d: Points) -> Points:
        return np.asarray(jac @ d - y[:, :2])

    def cost(d: Points) -> Points:
        return np.asarray(np.r_[(error(d)[train] / [0.05, 0.03]).ravel(), d / 0.08])

    section = least_squares(residual, [1.0, 1.0], bounds=(0.45, 1.5), loss="soft_l1")
    bend = least_squares(cost, np.zeros(3), bounds=(-0.2, 0.2), loss="soft_l1")
    if not section.success or not bend.success:
        return None
    k, delta = section.x, bend.x
    errors = np.column_stack(
        [
            np.abs(y[:, 2] - y[:, 3]),
            np.abs(width(k) - y[:, 3]),
            np.linalg.norm(y[:, :2], axis=1),
            np.linalg.norm(error(delta), axis=1),
        ]
    )
    return k, delta, errors[~train]


def refine_handle(
    vertices: Points,
    surface: Points,
    scale: float,
    basis: Points,
    center: Points,
    radius: float,
    observations: Iterable[Observation],
) -> HandleRefinement | None:
    """Refine a vessel with a long handle pointing along local negative X.

    Provide unscaled canonical vertices and area samples (65,536 for G11).
    The body frame has local coordinates (scale * xyz - center) @ basis / radius.
    Its Z axis is the body normal. Each observation supplies a frame index,
    rotation, translation and contour rays in camera XYZ (not pixel locations).
    Camera coordinates in body radii are local @ rotation.T + translation.

    Insufficient support or degenerate geometry returns None. Keep faces, colors,
    poses and scale unchanged. The caller should check face normals after writing
    a replacement mesh. Requires SciPy for fitting.
    """
    v, samples = np.asarray(vertices, dtype=float), np.asarray(surface, dtype=float)
    for points in (v, samples):
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("expected finite XYZ rows")
    if center.shape != (3,) or not np.isfinite(center).all() or not _rotation(basis):
        raise ValueError("expected a finite center and proper vessel basis")
    if not np.isfinite([radius, scale]).all() or min(radius, scale) <= 0:
        raise ValueError("expected positive finite radius and scale")
    if not len(v) or len(samples) < 512:
        return None
    z = (samples * scale - center) @ basis / radius
    tail = z[z[:, 0] < -1.25]
    if len(tail) < 64:
        return None
    base = np.median(tail[:, 1:], axis=0)
    tip = float(np.quantile(-tail[:, 0], 0.995))
    grip = z[(z[:, 0] < -tip + 0.45) & (z[:, 0] > -tip + 0.07)]
    if tip <= 1.7 or len(grip) < 32:
        return None
    half = np.diff(np.quantile(grip[:, 1:], [0.01, 0.99], axis=0), axis=0)[0] / 2
    if half.min() <= 1e-8:
        return None
    previous = -1
    rows, matrices, training = [], [], []
    for view in observations:
        i = view[0]
        if not isinstance(i, (int, np.integer)) or i <= previous:
            raise ValueError("expected increasing nonnegative frame indices")
        previous = i
        measurement = _measure(tail, base, tip, view)
        if measurement is not None:
            row, jac = measurement
            rows.append(row)
            matrices.append(jac)
            training.append((i // 10) % 3 != 1)
    train = np.asarray(training, dtype=bool)
    if len(rows) < 40 or min(train.sum(), (~train).sum()) < 10:
        return None
    result = _fit(np.asarray(matrices), np.asarray(rows), half, train)
    if result is None:
        return None
    k, delta, held = result
    xyz = (v * scale - center) @ basis / radius
    updated = xyz.copy()
    ramp = np.clip((-xyz[:, 0] - 1.04) / 0.61, 0, 1)[:, None]
    ramp = ramp * ramp * (3 - 2 * ramp)
    updated[:, 1:] += ramp * (xyz[:, 1:] - base) * (k - 1)
    updated += ramp * np.maximum(-xyz[:, :1] - 1.04, 0) * delta / (tip - 0.25 - 1.04)
    out = v + (updated - xyz) @ basis.T * radius / scale
    if not np.isfinite(out).all() or np.array_equal(out, v):
        return None
    return HandleRefinement(out, k, delta, len(rows), held)
