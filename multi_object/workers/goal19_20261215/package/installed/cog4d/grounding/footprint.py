"""Optional shared-dimension refinement for a rigid box on a stationary plane."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame

Points = NDArray[np.float64]
_CORNERS = np.array(list(product([-0.5, 0.5], repeat=3)))
_ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_AXES = np.array([np.cos(_ANGLES), np.sin(_ANGLES)])


@dataclass(frozen=True)
class FootprintFit:
    """An affine edit of the mesh and sparse world pose replacements."""

    center: Points
    axes: Points
    factors: Points
    initial_scale: float
    poses: dict[int, PoseState]

    def deform(self, vertices: Points) -> Points:
        """Apply the edit to unscaled vertices and retain canonical coordinates."""
        x = np.asarray(vertices, dtype=float) * self.initial_scale
        new = (
            ((x - self.center) @ self.axes) * self.factors
        ) @ self.axes.T + self.center
        return np.asarray(new / self.initial_scale)


@dataclass(frozen=True)
class _Frame:
    i: int
    rim: Points
    rays: Points
    basis: Points
    rotation: Points
    translation: Points
    points: Points
    camera: Points


def _yaw(a: float) -> Points:
    c, s = np.cos(a), np.sin(a)
    return np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _orient(x: Points) -> tuple[Points, Points, Points]:
    axes = np.linalg.eigh(np.cov(x.T))[1][:, ::-1]
    axes[:, 2] *= np.sign(np.linalg.det(axes))
    q = (x @ axes)[:8192]

    def volume(theta: float) -> float:
        lo, hi = np.quantile(q @ _yaw(theta), [0.002, 0.998], axis=0)
        return float(np.prod(hi - lo))

    theta = min(np.deg2rad(np.arange(-45, 45)), key=volume)
    axes = axes @ _yaw(theta)
    lo, hi = np.quantile(x @ axes, [0.002, 0.998], axis=0)
    return axes, axes @ ((lo + hi) / 2), hi - lo


def _rim(x: Points) -> Points:
    return np.asarray((x[:, :2] / x[:, 2:] @ _AXES).max(0))


def _center(h: Points) -> Points:
    return np.asarray(_AXES @ h / 24.0)


def _rectangle(xy: Points, opencv: bool) -> tuple[float, float, float]:
    if opencv:
        import cv2  # type: ignore[import-not-found]

        _, (a, b), angle = cv2.minAreaRect(xy.astype("f4"))
        return max(a, b), min(a, b), float(np.deg2rad(angle + (90 if b > a else 0)))
    from scipy.spatial import ConvexHull  # type: ignore[import-untyped]

    hull = xy[ConvexHull(xy).vertices]
    edges = np.roll(hull, -1, axis=0) - hull
    edges /= np.linalg.norm(edges, axis=1, keepdims=True)
    lengths = np.ptp(hull @ edges.T, axis=0)
    widths = np.ptp(hull @ np.column_stack([-edges[:, 1], edges[:, 0]]).T, axis=0)
    j = np.argmin(lengths * widths)
    a, b = lengths[j], widths[j]
    angle = np.arctan2(edges[j, 1], edges[j, 0])
    return max(a, b), min(a, b), float(angle + (np.pi / 2 if b > a else 0))


def _fit_pose(
    frame: _Frame, dim: Points, axes: Points, top: float, extent: float, yaw_seed: float
) -> tuple[Points, Points]:
    from scipy.optimize import least_squares  # type: ignore[import-untyped]

    n = axes[:, 2]
    init = np.arctan2(axes[:, 1] @ frame.basis[:, 0], axes[:, 0] @ frame.basis[:, 0])
    sign = 1.0 if n @ frame.basis[:, 2] >= 0 else -1.0
    flip = np.diag([1.0, sign, sign])
    ray = np.r_[_center(frame.rim), 1.0]
    origin = ray * ((top + dim[2] / 2) / (n @ ray))
    noise = 0.02 * extent

    def decode(t: Points) -> tuple[Points, Points]:
        center = origin + axes @ np.array([t[1] * extent, t[2] * extent, t[3] * noise])
        return axes @ _yaw(init + t[0]) @ flip, center

    def residual(t: Points) -> Points:
        w, y = decode(t)
        pred = _rim((_CORNERS * dim) @ w.T + y)
        return np.asarray(
            np.r_[(pred - frame.rim) * origin[2] / noise, t[3] * 2, t[1:3] * 2]
        )

    target = (yaw_seed - init + np.pi / 2) % np.pi - np.pi / 2
    scores = []
    for angle in np.r_[np.linspace(-np.pi / 2, np.pi / 2, 37, endpoint=False), target]:
        start = np.array([angle, 0.0, 0.0, 0.0])
        w, y = decode(start)
        pred = _rim((_CORNERS * dim) @ w.T + y)
        v = np.r_[_center(frame.rim - pred), 0.0] * y[2]
        start[1:3] = axes[:, :2].T @ (v - origin * (v @ n) / (origin @ n)) / extent
        err = residual(start)
        cost = np.mean(np.sqrt(1 + err * err) - 1) + 0.025 * np.abs(angle)
        scores.append((cost, start))
    best = min(scores, key=lambda pair: pair[0])[1]
    return decode(least_squares(residual, best, loss="soft_l1", max_nfev=18).x)


def _observe(
    i: int,
    frame: VisibleFrame,
    rays: Points,
    pose: PoseState,
    normal: Points,
    basis: Points,
) -> _Frame | None:
    camera = np.asarray(frame.world_from_camera, dtype=float)
    if (
        camera.shape != (4, 4)
        or not np.isfinite(camera).all()
        or not np.allclose(camera[3], [0, 0, 0, 1])
        or not np.allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(camera[:3, :3]) <= 0
    ):
        raise ValueError("expected a proper world_from_camera transform")
    pts = np.asarray(frame.camera_points, dtype=float)
    rays = np.asarray(rays, dtype=float)
    if any(x.ndim != 2 or x.shape[1] != 3 for x in (pts, rays)):
        raise ValueError("camera points and contour rays must have three columns")
    pts = pts[np.isfinite(pts).all(1) & (pts[:, 2] > 0)]
    if (
        len(pts) < 512
        or len(rays) < 3
        or not np.isfinite(rays).all()
        or (rays[:, 2] <= 0).any()
        or (rays @ normal <= 1.0e-6).any()
    ):
        return None
    h = _rim(rays)
    if (h[:24] + h[24:] <= 1e-9).any() or np.r_[_center(h), 1.0] @ normal <= 1e-6:
        return None
    rotation = camera[:3, :3].T @ pose.rotation
    offset = (pose.translation - camera[:3, 3]) @ camera[:3, :3]
    return _Frame(i, h, rays, rotation @ basis, rotation, offset, pts, camera)


def refine_footprint(
    surface: Points,
    initial_scale: float,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    contours: Mapping[int, Points],
    normal: Points,
    *,
    opencv: bool = False,
) -> FootprintFit | None:
    """Fit a fixed-camera track using only supported RGB observations.

    Use unscaled canonical area samples and camera rays (x/z, y/z, 1) on
    the mask boundary. The camera-space unit plane normal points away from
    the camera. OpenCV 4.9 reproduces the experiment's rectangle seed.
    Missing frames never acquire a pose. Keep the old track on rejection.
    """
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    n = np.asarray(normal, dtype=float)
    x = np.asarray(surface, dtype=float)
    if n.shape != (3,) or not np.isclose(np.linalg.norm(n), 1.0, atol=1e-6):
        raise ValueError("expected a unit support normal")
    if not np.isfinite(initial_scale) or initial_scale <= 0:
        raise ValueError("expected a positive finite initial scale")
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite canonical surface samples")
    if len(x) < 512 or len(poses) < 20:
        return None
    x = x * initial_scale
    basis, center, d = _orient(x)
    if min(d) <= 1e-10 or d[2] > 0.45 * d[1] or min(d[:2]) / max(d[:2]) < 0.55:
        return None
    err = np.median(abs(0.5 - np.max(abs(((x - center) @ basis) / d), axis=1)))
    if err > 0.09:
        return None
    a = np.array([1.0, 0.0, 0.0] if abs(n[0]) < 0.98 else [0.0, 1.0, 0.0])
    a -= n * (a @ n)
    a /= np.linalg.norm(a)
    axes = np.column_stack([a, np.cross(n, a), n])
    seq = []
    for i in sorted(set(poses) & set(frames) & set(contours)):
        item = _observe(i, frames[i], contours[i], poses[i], n, basis)
        if item is not None:
            seq.append(item)
    train = [q for q in seq if q.i // 10 % 2 == 0]
    if min(len(train), len(seq) - len(train)) < 10:
        return None
    if np.median([abs(n @ q.basis[:, 2]) for q in seq]) < 0.88 or np.std(
        [np.median(q.points @ n) for q in seq]
    ) > 0.10 * max(d):
        return None
    top = float(np.median([np.quantile(q.points[:512] @ n, 0.27) for q in train]))
    if top <= 0:
        return None
    extent = float(np.median(d[:2]))
    sizes = []
    angles = {}
    for q in seq:
        rays = q.rays @ axes
        xy = rays[:, :2] * top / rays[:, 2:]
        if np.linalg.matrix_rank(xy - xy.mean(0)) < 2:
            return None
        major, minor, angles[q.i] = _rectangle(xy, opencv)
        if minor <= 1e-9:
            return None
        if q.i // 10 % 2 == 0:
            sizes.append([major, minor])
    spans = np.median(sizes, 0)
    prior = d.copy()
    if np.max(np.std(sizes, axis=0) / spans) < 0.055 and d[2] < 0.3 * d[1]:
        prior[:2] = spans
        prior[2] = min(prior[2], 0.15 * prior[1])
    # Each silhouette tangent gives a linear constraint on shared side lengths.
    dims = prior.copy()
    for _ in range(5):
        matrices = []
        targets = []
        for q in train[::2]:
            w, y = _fit_pose(q, dims, axes, top, extent, angles[q.i])
            planes = np.column_stack([_AXES.T, -q.rim])
            matrices.append(np.abs(planes @ w) * 0.5)
            targets.append(-planes @ y)
        matrix = np.vstack(matrices)
        rhs = np.concatenate(targets)

        def residual(t: Points, m: Points = matrix, b: Points = rhs) -> Points:
            return np.asarray(
                np.r_[
                    (m @ (prior * t) - b) / (0.02 * extent),
                    np.sqrt(len(b)) * (t - 1) * [0.24, 0.24, 0.3],
                ]
            )

        fit = least_squares(
            residual,
            dims / prior,
            bounds=([0.7, 0.7, 0.6], [1.45, 1.45, 1.35]),
            loss="soft_l1",
        )
        dims = prior * fit.x
    factors = dims / d
    alt = (((x - center) @ basis) * factors) @ basis.T + center
    trees = [cKDTree(cloud) for cloud in [x, alt]]
    updates = {}
    for q in seq:
        w, y = _fit_pose(q, dims, axes, top, extent, angles[q.i])
        rot = w @ basis.T
        trans = y - rot @ center
        costs = []
        for j, (cloud, r, b) in enumerate(
            [(x, q.rotation, q.translation), (alt, rot, trans)]
        ):
            pts = q.points[:512]
            proj = cloud[:8192] @ r.T + b
            if np.any(proj[:, 2] <= 0):
                return None
            edge = abs(_rim(proj) - q.rim) * np.median(pts[:, 2])
            dist = trees[j].query((pts - b) @ r)[0]
            costs.append(
                np.mean(np.minimum(edge, 0.15 * extent))
                + np.mean(np.minimum(dist, 0.14 * extent))
            )
        if costs[1] < costs[0] * 1.15:
            cam = q.camera[:3, :3]
            left, _, right = np.linalg.svd(cam @ rot)
            updates[q.i] = PoseState(left @ right, q.camera[:3, 3] + cam @ trans)
    return FootprintFit(center, basis, factors, initial_scale, updates)
