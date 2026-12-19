"""Optional single-camera silhouette scale and robust rigid pose refinement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.geometry import rotate_points
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame

if TYPE_CHECKING:
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

Points = NDArray[np.float64]
_ANGLES = np.arange(32) * np.pi / 16
_AXES = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])


@dataclass(frozen=True)
class DenseRefinement:
    """Sparse replacements. Apply shared_scale only to the returned world poses."""

    factor: float
    shared_scale: float
    poses: dict[int, PoseState]


@dataclass(frozen=True)
class _View:
    camera: Points
    rotation: Points
    samples: Points
    rim: Points
    ray: Points
    depth: float
    rotated: Points
    ratio: float


def _rim(x: Points) -> Points:
    return np.asarray(np.quantile((x[:, :2] / x[:, 2:]) @ _AXES, 0.995, axis=0))


def _width(a: Points) -> Points:
    return a[:16] + a[16:]


def _center(a: Points) -> Points:
    return np.asarray((a @ _AXES.T) / 16)


def _view(
    frame: VisibleFrame, pose: PoseState, mesh: Points, size: float
) -> _View | None:
    cam = np.asarray(frame.world_from_camera, dtype=float)
    if (
        cam.shape != (4, 4)
        or not np.isfinite(cam).all()
        or not np.allclose(cam[3], [0, 0, 0, 1])
        or not np.allclose(cam[:3, :3].T @ cam[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(cam[:3, :3]) <= 0
    ):
        raise ValueError("expected proper world_from_camera")
    x = np.asarray(frame.camera_points, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("expected camera XYZ")
    x = x[np.isfinite(x).all(1) & (x[:, 2] > 0)][:4096]
    if len(x) < 256:
        return None
    rim = _rim(x)
    ray = np.r_[_center(rim), 1.0]
    z = float(np.quantile(x[:, 2], 0.1))
    z0 = float(np.median(x[:, 2]))
    if z < 0.72 * z0:
        z = float(np.quantile(x[:, 2], 0.25))
    r = cam[:3, :3].T @ pose.rotation
    q = rotate_points(mesh[:4096], r)
    projected = q + ray * max(z0, size)
    if projected[:, 2].min() <= 0 or np.min(_width(rim)) <= 1e-12:
        return None
    model = _width(_rim(projected))
    if model.min() <= 1e-12:
        return None
    ratio = float(np.median(_width(rim) / model))
    return _View(cam, r, x[:512], rim, ray, z, q, ratio)


def _scale(views: list[_View], size: float) -> float:
    # Correct the front-to-center offset twice, subsampling in temporal order.
    factor = float(np.clip(np.median([v.ratio for v in views]), 0.45, 3.5))
    for _ in range(2):
        ratios = []
        for v in views[::3]:
            depth = v.depth - np.quantile(v.rotated[:, 2], 0.035) * factor
            projected = v.rotated * factor + v.ray * depth
            if depth > size * factor * 0.7 and projected[:, 2].min() > 0:
                model = _width(_rim(projected))
                if model.min() > 1e-12:
                    ratios.append(float(np.median(_width(v.rim) / model)))
        if ratios:
            factor = float(np.clip(factor * np.median(ratios), 0.45, 3.5))
    return factor


def _fit(
    view: _View, mesh: Points, tree: cKDTree, span: float, factor: float
) -> tuple[Points, Points] | None:
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    r, x = view.rotation, view.samples
    c = view.ray * (view.depth - np.quantile(view.rotated[:, 2], 0.035) * factor)
    q = view.rotated * factor
    if c[2] < 0.65 * span or q[:, 2].min() + c[2] <= 0:
        return None
    c[:2] += c[2] * _center(view.rim - _rim(q + c))
    normal = np.column_stack((_AXES.T, -view.rim))
    for _ in range(12):
        # Linearize the silhouette at its current supporting surface points.
        surface = rotate_points(mesh[:2048], r) * factor
        if surface[:, 2].min() + c[2] <= 0:
            return None
        proj = (surface[:, :2] + c[:2]) / (surface[:, 2:] + c[2])
        edge = surface[np.argmax(proj @ _AXES, axis=0)]
        delta = -np.sum(normal * (edge + c), axis=1) / span - 0.009
        jac = np.column_stack((np.cross(edge / span, normal), normal))
        w = np.minimum(1.0, 0.04 / np.maximum(abs(delta), 1e-8)) / 32
        lhs = jac.T @ (w[:, None] * jac)
        rhs = jac.T @ (w * delta)

        # Robust point-to-point ICP. Normalize lengths by the shared object span.
        dist, ind = tree.query(rotate_points(x - c, r.T))
        pts = rotate_points(mesh[ind], r) * factor
        gap = (x - c - pts) / span
        weights = np.minimum(1.0, (0.055 * span / np.maximum(dist, 1e-8)) ** 2)
        weights *= 1.15 / len(weights)
        xx, yy, zz = (pts / span).T
        skew = np.zeros((len(xx), 3, 6))
        skew[:, 0, 1] = zz
        skew[:, 0, 2] = -yy
        skew[:, 1, 0] = -zz
        skew[:, 1, 2] = xx
        skew[:, 2, 0] = yy
        skew[:, 2, 1] = -xx
        skew[:, :, 3:] = np.eye(3)
        jac = skew.reshape(-1, 6)
        w = np.repeat(weights, 3)
        lhs += jac.T @ (w[:, None] * jac)
        rhs += jac.T @ (w * gap.ravel())
        # Anchor the front surface depth along the optical axis.
        lhs[5, 5] += 0.28
        rhs[5] += 0.28 * (view.depth - c[2] - np.quantile(surface[:, 2], 0.035)) / span
        step = np.linalg.solve(lhs + np.diag([0.025] * 3 + [0.04] * 3), rhs)
        c += step[3:] * span
        r = Rotation.from_rotvec(step[:3]).as_matrix() @ r
    if (mesh @ r[2]).min() * factor + c[2] <= 0:
        return None
    u, _, vt = np.linalg.svd(view.camera[:3, :3] @ r)
    return u @ vt, c


def _reconsider_rotations(
    views: Mapping[int, _View],
    frames: Mapping[int, VisibleFrame],
    initial: Mapping[int, tuple[Points, Points]],
    mesh: Points,
    tree: cKDTree,
    size: float,
    factor: float,
) -> dict[int, tuple[Points, Points]]:
    """Refit adjacent world rotations against the current camera's own points.

    Each proposal starts from the first pass, so it cannot propagate across
    rejected frames or depend on traversal order. The ICP step uses the first
    512 points. The remaining samples check surface distance at the new pose.
    The silhouette is common to both stages.
    """
    span = size * factor

    def loss(view: _View, held: Points, world: Points, xyz: Points) -> float:
        local = view.camera[:3, :3].T @ world
        distances = tree.query(rotate_points(held - xyz, local.T))[0]
        points = rotate_points(mesh[:4096], local) * factor + xyz
        if points[:, 2].min() <= 0:
            return float("inf")
        edges = np.abs(_rim(points) - view.rim) * xyz[2]
        return float(
            np.minimum(distances / span, 0.10).mean()
            + 0.6 * np.minimum(edges / span, 0.12).mean()
        )

    result = dict(initial)
    for i, (rotation, center) in initial.items():
        view = views[i]
        cloud = frames[i].camera_points
        valid = np.isfinite(cloud).all(axis=1) & (cloud[:, 2] > 0)
        held = cloud[valid][512:1024]
        if len(held) < 256:
            continue
        camera = view.camera[:3, :3]

        baseline = loss(view, held, rotation, center)
        best = 0.95 * baseline
        for j in (i - 1, i + 1):
            if j not in initial:
                continue
            seed = initial[j][0]
            # A nearby initialization would fall in the same local basin.
            if np.trace(rotation.T @ seed) >= 1 + 2 * np.cos(np.deg2rad(15)):
                continue
            r = camera.T @ seed
            candidate = replace(view, rotation=r, rotated=rotate_points(mesh[:4096], r))
            fit = _fit(candidate, mesh, tree, span, factor)
            if fit is not None and (cost := loss(view, held, *fit)) < best:
                best = cost
                result[i] = fit
    return result


def refine_dense_track(
    surface: Points,
    initial_scale: float,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    *,
    depth_factor: float = 1.0,
    neighbor_refit: bool = False,
) -> DenseRefinement:
    """Fit one scale and independent rigid poses for supported feature frames.

    Pass unscaled area samples in random order, world poses and single-camera
    mask points excluding feature matches. Only the input rotations initialize
    fitting. Translation comes from projected support and visible depth. At least
    four usable frames are required. Missing or rejected frames have no update.
    The optional camera-centered depth correction is applied after fitting.
    The returned factor excludes this correction, shared_scale includes it.
    """
    from scipy.spatial import cKDTree

    v = np.asarray(surface, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4096 or not np.isfinite(v).all():
        raise ValueError("expected at least 4096 finite canonical surface samples")
    if not all(np.isfinite(a) and a > 0 for a in (initial_scale, depth_factor)):
        raise ValueError("expected positive finite scale and depth factor")
    if not set(frames).issubset(poses) or any(i < 0 for i in poses):
        raise ValueError("expected nonnegative frame indices with feature poses")
    scaled = v * initial_scale
    origin = scaled.mean(0)
    mesh = scaled - origin
    size = float(np.ptp(mesh, axis=0).max())
    if size <= 1e-12 or np.linalg.matrix_rank(mesh) < 2:
        raise ValueError("degenerate surface")
    views = {}
    for i in sorted(frames):
        view = _view(frames[i], poses[i], mesh, size)
        if view is not None:
            views[i] = view
    if len(views) < 4:
        return DenseRefinement(1.0, initial_scale * depth_factor, {})
    factor = _scale(list(views.values()), size)
    tree = cKDTree(mesh * factor)
    initial = {}
    for i, view in views.items():
        fit = _fit(view, mesh, tree, size * factor, factor)
        if fit is not None:
            initial[i] = fit
    if neighbor_refit:
        initial = _reconsider_rotations(
            views, frames, initial, mesh, tree, size, factor
        )
    updates = {}
    for i, (rotation, center) in initial.items():
        cam = views[i].camera
        shift = cam[:3, 3] + depth_factor * (
            cam[:3, :3] @ center - rotation @ origin * factor
        )
        updates[i] = PoseState(rotation, shift)
    return DenseRefinement(factor, initial_scale * depth_factor * factor, updates)
