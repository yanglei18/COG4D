"""Optional cuboid refinement for a stationary camera, using only predicted inputs.

Fit pinhole silhouettes on a subset of the track. Keep the original completion
unless the estimated aspect ratios generalize to separate blocks of frames.
The fitted centers and yaw angles are nuisance variables, never output poses.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cog4d.completion.consensus import Points, _points
from cog4d.grounding.footprint import _CORNERS, _orient

_THETA = np.arange(96) * np.pi / 48
_DIRECTIONS = np.column_stack((np.cos(_THETA), np.sin(_THETA)))


@dataclass(frozen=True)
class BoxView:
    """Axis columns and box center in camera coordinates, plus silhouette support.

    Express the center in the same units as the canonical box dimensions.
    Divide by pose scale first if the frame has its own similarity transform.
    """

    axes: Points
    center: Points
    support: Points


@dataclass(frozen=True)
class BoxShape:
    """Center, local axes and edge lengths in the mesh coordinate system."""

    axes: Points
    center: Points
    size: Points

    def deform(self, vertices: Points, factors: Points) -> Points:
        """Apply the shared shape correction. Keep faces, colors and poses."""
        if factors.shape != (3,) or not np.isfinite(factors).all() or min(factors) <= 0:
            raise ValueError("Invalid box factors")
        matrix = (self.axes * factors) @ self.axes.T
        return np.asarray((_points(vertices) - self.center) @ matrix + self.center)


def box_shape(samples: Points) -> BoxShape | None:
    """Estimate a box from uniformly sampled mesh surface points."""
    cloud = _points(samples)
    if len(cloud) < 24 or np.linalg.matrix_rank(cloud - cloud.mean(0)) < 3:
        return None
    axes, center, size = _orient(cloud)
    short, long = sorted(size[:2])
    if min(size) <= 0 or size[2] > 0.45 * short or short < 0.55 * long:
        return None
    local = (cloud - center) @ axes
    deviation = np.median(abs((abs(local) * 2 / size).max(1) - 1))
    if deviation > 0.11 and not (size[2] <= 0.22 * short and deviation < 0.22):
        return None
    return BoxShape(axes, center, size)


def contour_support(
    contour: Points, pixel_rays: Points, image_size: tuple[int, int]
) -> Points | None:
    """Convert the predicted outline to supports in normalized camera coordinates.

    image_size is (width, height). The row-vector pixel_rays convention is
    the same as in edge_width.measure_end_face. Skip truncated observations.
    """
    if (
        contour.ndim != 2
        or contour.shape[1] != 2
        or pixel_rays.shape != (3, 3)
        or not np.isfinite(contour).all()
        or not np.isfinite(pixel_rays).all()
        or min(image_size) <= 4
    ):
        raise ValueError("Invalid camera or contour")
    if (
        len(contour) < 8
        or (contour < 2).any()
        or (contour >= np.array(image_size) - 2).any()
        or np.linalg.matrix_rank(pixel_rays) < 3
    ):
        return None
    uv = np.column_stack(
        ((contour.astype(float) + 0.5) / image_size, np.ones(len(contour)))
    )
    rays = uv @ pixel_rays
    if np.any(rays[:, 2] <= 0):
        return None
    xy = rays[:, :2] / rays[:, 2:]
    if np.linalg.matrix_rank(xy - xy.mean(0)) < 2:
        return None
    return np.asarray((xy @ _DIRECTIONS.T).max(axis=0))


def _fit(
    h: Points, n: Points, X: Points, Y: Points, C: Points, ratios: Points, *, free: bool
) -> tuple[Points, Points, Points, Points]:
    """Damped robust fit on active silhouette vertices, one solve per view.

    Fix one side to unit length to remove monocular scale ambiguity. The
    derivative of a projected support s along d is (d_x, d_y, -s) / depth.
    """
    dirs = _DIRECTIONS
    count = len(h)
    z = np.broadcast_to(n, X.shape)
    cx = C.copy()
    b = np.broadcast_to(np.log(ratios), (count, 2)).copy()
    phi = np.zeros((count, 1))
    idx = np.arange(count)[:, None]
    width = (h[:, :48] + h[:, 48:]).max(1)[:, None]
    eye = np.eye(6 if free else 4)
    for it in range(23):
        co, si = np.cos(phi), np.sin(phi)
        x, y = co * X + si * Y, co * Y - si * X
        R = np.stack([x, y * np.exp(b[:, 0:1]), z * np.exp(b[:, 1:2])], axis=1)
        V = _CORNERS @ R + cx[:, None, :]
        support = (V[:, :, :2] / np.maximum(V[:, :, 2:], 0.08)) @ dirs.T
        j = support.argmax(axis=1)
        predicted = np.take_along_axis(support, j[:, None, :], 1)[:, 0]
        e = (predicted - h) / width
        if it == 22:
            break
        den = np.maximum(V[idx, j, 2], 0.08) * width
        dr = (
            np.concatenate(
                [np.broadcast_to(dirs, (count, *dirs.shape)), -predicted[:, :, None]],
                axis=2,
            )
            / den[:, :, None]
        )
        T = _CORNERS[j]
        A = dr @ np.stack([y, -x * np.exp(b[:, 0:1])], axis=2)
        yaw = np.sum(A * T[:, :, :2], axis=2, keepdims=True)
        J = np.concatenate([dr, yaw], axis=2)
        if free:
            J = np.concatenate(
                [J, (dr @ R[:, 1:].transpose(0, 2, 1)) * T[:, :, 1:]], axis=2
            )
        # Shrink the robust scale as the predicted contour approaches the data.
        sigma = max(0.006, 0.06 * (0.83**it))
        w = 1 / (1 + (e / sigma) ** 2)
        wt = (J * w[:, :, None]).transpose(0, 2, 1)
        lhs = wt @ J + max(0.00002, 0.01 * (0.75**it)) * eye
        rhs = -(wt @ e[:, :, None])
        if free:
            lhs[:, 4:, 4:] += 0.0002 * np.eye(2)
            rhs[:, 4:, 0] -= 0.0002 * (b - np.log(ratios))
        step = np.linalg.solve(lhs, rhs)[:, :, 0]
        step /= np.maximum(1, np.abs(step).max(1, keepdims=True) * 2)
        cx += step[:, :3]
        cx[:, 2] = np.clip(cx[:, 2], 1.3, 16)
        phi += step[:, 3:4]
        if free:
            b = np.clip(b + step[:, 4:], np.log(0.025), np.log(2.0))
    cost = np.mean(np.log1p((e / 0.006) ** 2), axis=1)
    cost[V[:, :, 2].min(1) <= 0.08] = np.inf
    return np.exp(b), cost, phi[:, 0], np.median(np.abs(e), axis=1)


def refine_box_ratios(
    size: Points, normal: Points, views: Mapping[int, BoxView]
) -> Points | None:
    """Return positive axis multipliers or None to retain the original mesh.

    Use frame numbers before subsampling and exclude completion inputs.
    normal is the unit support-plane normal estimated from the input view.
    Fit on two blocks out of three, refitting only yaw and translation on
    the held-out blocks for both proposed and original proportions.
    """
    if (
        size.shape != (3,)
        or not np.isfinite(size).all()
        or min(size) <= 0
        or normal.shape != (3,)
        or not np.isclose(np.linalg.norm(normal), 1, atol=1e-6)
    ):
        raise ValueError("Expected positive box dimensions and a unit plane normal")
    if len(views) < 24:
        return None
    for i, v in views.items():
        if (
            i < 0
            or v.axes.shape != (3, 3)
            or v.center.shape != (3,)
            or v.support.shape != (len(_DIRECTIONS),)
            or not all(np.isfinite(x).all() for x in (v.axes, v.center, v.support))
            or not np.allclose(v.axes.T @ v.axes, np.eye(3), atol=1e-5)
            or np.linalg.det(v.axes) <= 0
            or v.center[2] <= 0
            or np.any(v.support[:48] + v.support[48:] <= 1e-9)
        ):
            raise ValueError("Invalid box view")
    frames = np.array(sorted(views))
    obs = [views[int(i)] for i in frames]
    axes = np.stack([v.axes for v in obs])
    # Choose the common vertical axis, including boxes standing on a short side.
    score = np.abs(normal @ axes)
    k = int(np.argmax(np.median(score, axis=0)))
    if np.median(score[:, k]) < 0.9:
        return None
    j = next(i for i in range(3) if i != k)
    perm = [j, 3 - j - k, k]
    vertical = score[:, k] > 0.85
    train = vertical & ((frames // 10) % 3 != 1)
    test = vertical & ~train
    if train.sum() < 16 or test.sum() < 8:
        return None
    x = axes[:, :, j] - (axes[:, :, j] @ normal)[:, None] * normal
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    y = np.cross(normal, x)
    lengths = size[perm]
    ratios = lengths[1:] / lengths[0]
    start = np.stack([v.center for v in obs]).astype(float) / lengths[0]
    h = np.stack([v.support for v in obs])
    pred, err, angles, med = _fit(
        h[train], normal, x[train], y[train], start[train], ratios, free=True
    )
    ok = (med < 0.015) & (np.abs(angles) < 0.6) & (err < 2)
    if ok.sum() < 12:
        return None
    proposed = np.median(pred[ok], axis=0)
    mad = np.median(abs(pred[ok] / proposed - 1), axis=0)
    factors = np.ones(3)
    factors[perm[1:]] = proposed / ratios
    factors *= np.sum(size[:2]) / np.dot(factors[:2], size[:2])
    if mad.max() > 0.16 or (factors < 0.4).any() or (factors > 1.65).any():
        return None

    def loss(r: Points) -> Points:
        return _fit(h[test], normal, x[test], y[test], start[test], r, free=False)[1]

    old, new = loss(ratios), loss(proposed)
    if not all(np.isfinite(a).all() for a in (old, new, factors)):
        return None
    if np.median(new / np.maximum(old, 1e-9)) > 0.95 or np.mean(new < old) < 0.60:
        return None
    return factors
