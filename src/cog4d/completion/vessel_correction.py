"""Recover a shallow circular shell from a mesh and lower silhouette tangencies."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.evaluation.geometry import sample_mesh_surface
from cog4d.grounding.contact_refinement import fit_vessel

Points = NDArray[np.float64]
Faces = NDArray[np.integer]
_DOWN = np.array([1.0, 1.0, -1.0])


@dataclass(frozen=True)
class VesselObservation:
    """Camera-space rim center in rim radii, unit normal facing the camera.

    Radius is the outer side support in rim radii. Height is the apparent
    lower tangent intercept in side radii, before accounting for curvature.
    """

    index: int
    center: Points
    normal: Points
    radius: float
    height: float


def _circle(xy: Points, axes: Points, radii: Points) -> tuple[Points, Points] | None:
    """Back-project the ellipse cone, selecting the upward-facing opening."""
    a = axes @ np.diag(1 / np.square(radii)) @ axes.T
    m = np.eye(3)
    m[:2, 2] = -xy
    q = (
        m.T
        @ np.block([[a, np.zeros((2, 1))], [np.zeros((1, 2)), -np.ones((1, 1))]])
        @ m
    )
    values, v = np.linalg.eigh(q)
    low, mid, high = values
    if not low < 0 < mid <= high:
        return None
    u, w = np.sqrt([(high - mid) / (high - low), (mid - low) / (high - low)])
    options = []
    for sign in (-1.0, 1.0):
        n = u * sign * v[:, 2] + w * v[:, 0]
        c = np.linalg.solve(q, n)
        if c @ q @ c >= 0:
            return None
        c *= np.sign(c[2]) * np.sqrt(-mid / (c @ q @ c))
        options.append((c, -n if c @ n > 0 else n))
    return min(options, key=lambda pair: pair[1][1] - xy[1] * pair[1][2])


def observe_vessel(
    index: int,
    image: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    inverse_intrinsics: Points,
    *,
    aperture: NDArray[np.bool_] | None = None,
) -> VesselObservation | None:
    """Measure an upright opening using optional OpenCV.

    Supply a segmented aperture for arbitrary materials. Otherwise the default
    detector assumes a bright neutral interior. RGB or BGR bytes are accepted.
    Row vectors [u/width, v/height, 1] at pixel centers multiply the supplied
    inverse intrinsics on the right to give rays with unit Z.
    """
    from importlib import import_module

    try:
        cv2 = import_module("cv2")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "observe_vessel requires OpenCV. Install cog4d[refinement]."
        ) from exc

    h, w = mask.shape
    if (
        image.shape != (h, w, 3)
        or image.dtype != np.uint8
        or (aperture is not None and aperture.shape != mask.shape)
        or inverse_intrinsics.shape != (3, 3)
        or not np.isfinite(inverse_intrinsics).all()
        or not np.allclose(inverse_intrinsics[:, 2], [0, 0, 1])
    ):
        raise ValueError("inconsistent image, aperture or camera geometry")
    y, x = np.nonzero(mask)
    if len(x) < 2000 or min(x.min(), y.min(), w - 1 - x.max(), h - 1 - y.max()) < 3:
        return None
    top, left = y.min(), x.min()
    crop = np.s_[top : y.max() + 1, left : x.max() + 1]
    m = mask[crop].astype(bool)
    if aperture is None:
        a = image[crop].astype(float)
        opening = (a.min(2) > 68) & (a.min(2) > 0.54 * a.max(2))
    else:
        opening = aperture[crop]
    region = cv2.morphologyEx(
        (m & opening).astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )

    def rays(uv: Points) -> Points:
        p = (
            np.c_[(uv + [left + 0.5, top + 0.5]) / [w, h], np.ones(len(uv))]
            @ inverse_intrinsics
        )
        return np.asarray(p[:, :2] / p[:, 2:])

    contours = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.13 * len(x):
        return None
    raw = rays(contour[:, 0, :])
    hull = cv2.convexHull(raw.astype("float32"))[:, 0]
    if len(hull) < 15:
        return None
    for tolerance in (0.045, 0.025, 0.025):
        pos, dims, angle = cv2.fitEllipse(hull.astype("float32"))
        radii = np.array(dims) / 2
        xy = np.array(pos)
        if (
            not 0.025 < radii.max() < 0.45
            or not 0.21 < radii.min() / radii.max() < 0.93
        ):
            return None
        co, si = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        axes = np.array([[co, -si], [si, co]])
        param = (raw - xy) @ axes / radii
        pick = abs(np.linalg.norm(param, axis=1) - 1) < tolerance
        if pick.sum() < 80:
            return None
        hull = raw[pick]
    bins = np.histogram(np.arctan2(*param[pick].T), np.linspace(-np.pi, np.pi, 49))[0]
    circle = _circle(xy, axes, radii)
    if np.count_nonzero(bins) < 28 or circle is None:
        return None
    c, n = circle
    down = xy * n[2] - n[:2]
    down /= np.linalg.norm(down)
    if down[1] < 0.6:
        return None
    side = np.array([down[1], -down[0]])
    border = cv2.findContours(
        m.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    pixels = rays(np.vstack(border)[:, 0])
    lateral = (pixels - xy) @ side / radii.max()
    body = pixels[abs(lateral) < 1.18]
    if len(body) < 70:
        return None

    def support(delta: float) -> tuple[float, float, float]:
        direction = down * np.cos(delta) + side * np.sin(delta)
        line = np.r_[direction, -(body @ direction).max()]
        plane = line @ n
        return float(line @ c), float(np.linalg.norm(line - plane * n)), float(plane)

    sign = 1 if abs(lateral.max()) > abs(lateral.min()) else -1
    e, b, _ = support(-sign * np.pi / 2)
    if b <= 0 or not 0.975 < -e / b < 1.12:
        return None
    radius = -e / b
    heights = []
    for delta in np.linspace(-0.49, 0.49, 13):
        e, b, g = support(delta)
        if g < -0.3:
            heights.append((e + radius * b) / g / radius)
    if len(heights) < 8 or np.std(heights) > 0.04:
        return None
    depth = float(np.median(heights))
    if not 0.12 < depth < 1.2:
        return None
    return VesselObservation(index, c, n, radius, depth)


@dataclass(frozen=True)
class VesselCorrection:
    """Candidate mesh and rim frame. Height and fillet are in rim radii."""

    vertices: Points
    center: Points
    axes: Points
    radius: float
    height: float
    fillet: float
    train: tuple[int, ...]
    held: tuple[int, ...]
    # Material coordinate of the grip before the fillet moves the attachment.
    grip_x: Points | None = None

    def local(self, vertices: Points) -> Points:
        """Depth increases into the vessel. The extension points along -X."""
        return np.asarray((vertices - self.center) @ self.axes * _DOWN / self.radius)

    def world(self, local: Points) -> Points:
        return np.asarray((local * _DOWN * self.radius) @ self.axes.T + self.center)


def _fit(
    views: Iterable[VesselObservation], prior: float, excluded: Iterable[int]
) -> tuple[float, float, float, tuple[int, ...], tuple[int, ...]] | None:
    from scipy.optimize import least_squares  # type: ignore[import-untyped]

    rows = []
    seen = set(excluded)
    for view in views:
        n = np.asarray(view.normal, dtype=float)
        c = np.asarray(view.center, dtype=float)
        if (
            view.index in seen
            or n.shape != (3,)
            or c.shape != (3,)
            or not np.isclose(np.linalg.norm(n), 1)
            or not 0.9 < view.radius < 1.2
            or not 0 < view.height < 1.5
            or not np.isfinite(c).all()
            or c[2] <= 0
        ):
            continue
        c = c / view.radius
        z = -n @ c
        r = np.linalg.norm(c + z * n)
        if z <= 0 or r <= 1:
            continue
        slope = (z + view.height) / (r - 1)
        # A rounded corner removes this fraction of its fillet radius
        # from the support of the corresponding sharp corner.
        rows.append(
            (view.index, 1 + slope - np.hypot(1, slope), view.height, view.radius)
        )
        seen.add(view.index)
    if len(rows) < 24:
        return None
    data = np.asarray(sorted(rows))
    hold = (data[:, 0].astype(int) // 10) % 3 == 1
    train, test = data[~hold], data[hold]
    if len(train) < 16 or len(test) < 8 or np.ptp(train[:, 1]) < 0.16:
        return None
    flat = np.median(train[:, 2])
    opt = least_squares(
        lambda p: p[0] - p[1] * train[:, 1] - train[:, 2],
        [flat, 0.1],
        loss="soft_l1",
        f_scale=0.012,
    )
    depth, curve = opt.x
    if not opt.success or not (
        0.03 < curve < min(0.6, depth) and 0.6 < depth / prior < 1.4
    ):
        return None
    before = abs(test[:, 2] - flat)
    after = abs(depth - curve * test[:, 1] - test[:, 2])
    if np.mean(after < before) < 0.65 or np.median(after) > 0.75 * np.median(before):
        return None
    return (
        float(depth),
        float(curve),
        float(np.median(train[:, 3])),
        tuple(map(int, train[:, 0])),
        tuple(map(int, test[:, 0])),
    )


def _smooth(t: Points) -> Points:
    p = t.clip(0, 1)
    return np.asarray(p * p * (3 - 2 * p))


def _radius(q: Points) -> Points:
    return np.linalg.norm(q[:, :2], axis=1)


def _harmonics(q: Points, order: int) -> Points:
    phase = np.arctan2(q[:, 1], q[:, 0])[:, None] * np.arange(1, order + 1)
    return np.asarray(np.c_[np.ones(len(q)), np.cos(phase), np.sin(phase)])


def _robust(a: Points, b: Points) -> Points:
    from scipy.optimize import least_squares

    result = least_squares(
        lambda p: a @ p - b,
        np.linalg.lstsq(a, b, rcond=None)[0],
        loss="soft_l1",
        f_scale=0.003,
    )
    return np.asarray(result.x)


def _rings(q: Points, *, rim: bool = False) -> Points:
    """One upper lip or outer wall sample per sector, omitting empty sectors."""
    r = _radius(q)
    angle = np.arctan2(q[:, 1], q[:, 0])
    keep = (r > 0.8) & (r < 1.09) if rim else r < 1.08
    limit = 152 if rim else 176  # Exclude the attachment from the upper lip.
    ids = []
    for t in np.radians(np.arange(-limit, limit + 1, 4)):
        j = np.flatnonzero((abs(t - angle) < np.radians(2)) & keep)
        if len(j):
            ids.append(j[q[j, 2].argmin() if rim else r[j].argmax()])
    return q[ids]


def _section(q: Points, faces: Faces, z: float) -> Points:
    p = q[faces]
    below = p[:, :, 2] < z
    i, j = np.where(below & ~np.roll(below, -1, axis=1))
    a, b = p[i, j], p[i, (j + 1) % 3]
    return _rings(a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None])


def _circularize(
    q: Points, faces: Faces, prior: float, side: float
) -> tuple[Points, float] | None:
    """Flatten the lip and remove low-order radial variation from wall sections."""
    from scipy.optimize import least_squares

    # Distances in initial body radii. Cap section depths on shallower bowls.
    wall_depth = min(0.18, prior * 0.33)
    wall = _section(q, faces, wall_depth)
    if len(wall) < 60:
        return None
    fit = least_squares(
        lambda p: np.linalg.norm(wall[:, :2] - p[:2], axis=1) - p[2],
        [0, 0, 1],
        loss="soft_l1",
        f_scale=0.02,
    )
    center = fit.x[:2]
    if (
        not fit.success
        or np.linalg.norm(center) > 0.15
        or np.median(abs(fit.fun)) > 0.06
    ):
        return None
    q[:, :2] -= center
    lip = _rings(q, rim=True)
    if len(lip) < 60:
        return None
    h = _robust(_harmonics(lip, 2), lip[:, 2])
    z = q[:, 2]
    r = _radius(q)
    taper = _smooth((1.40 - r) / 0.34) * _smooth(r / 0.78)
    z -= (_harmonics(q, 2)[:, 1:] @ h[1:]) * taper * _smooth((0.55 - z) / 0.45)
    layers = [h[0] + 0.025, wall_depth, min(0.36, prior * 0.65), min(0.46, prior * 0.8)]
    if layers[0] >= wall_depth:
        return None
    offsets = []
    base = []
    basis = _harmonics(q, 3)
    for d in layers:
        ring = _section(q, faces, d)
        pts = ring[(ring[:, 0] > -0.85) | (abs(ring[:, 1]) > 0.40)]
        if len(pts) < 55:
            return None
        base.append(np.median(_radius(ring)))
        offsets.append(basis @ _robust(_harmonics(pts, 3), _radius(pts)))
    target = base[0]
    for j in range(1, len(layers)):
        offsets[j] -= target * (side - 1) + min(0, base[j] - base[1])
    offset = offsets[0].copy()
    for j, (lo, hi) in enumerate(zip(layers[:-1], layers[1:], strict=True)):
        offset += _smooth((z - lo) / (hi - lo)) * (offsets[j + 1] - offsets[j])
    q[:, :2] *= (1 + taper * (target - offset) / np.maximum(r, 0.001))[:, None]
    rim = _rings(q, rim=True)
    if len(rim) < 60 or np.ptp(np.percentile(rim[:, 2], [5, 95])) > 0.05:
        return None
    return np.r_[center, np.median(rim[:, 2])], float(target)


def _round_base(q: Points, depth: float, curve: float) -> bool:
    """Pool outer residuals along meridian rays and move both walls together."""
    from scipy.ndimage import gaussian_filter1d  # type: ignore[import-untyped]

    r, h = _radius(q), q[:, 2]
    dr, dh = r - 1 + curve, h - depth + curve
    dist = np.hypot(dr.clip(0), dh.clip(0))
    sdf = dist + np.minimum(np.maximum(dr, dh), 0) - curve
    theta = np.arctan2(h, r)
    bins = np.linspace(0, np.pi / 2, 91)
    body = (r < 1.07) & ((q[:, 0] > -0.8) | (abs(q[:, 1]) > 0.4) | (h > 0.24))
    profile = []
    for t in bins:
        samples = sdf[body & (abs(theta - t) < np.pi / 180)]
        if len(samples) < 3:
            return False
        profile.append(np.percentile(samples, 85))
    correction = -np.interp(theta, bins, gaussian_filter1d(profile, 2)) * _smooth(
        (h - 0.06) / 0.19
    )
    # Let the attachment follow the wall. Keep the distal half of the grip
    # fixed, including on shapes with a short or downward-sloping handle.
    length = max(float(r.max()) - 1, 0.01)
    correction *= _smooth((1 + 0.5 * length - r) / (0.1 * length))
    if np.any((correction != 0) & (dist <= 0.08)) or np.max(abs(correction)) > 0.2:
        return False
    q[:, :2] *= (1 + correction * dr.clip(0) / np.maximum(dist * r, 1e-7))[:, None]
    q[:, 2] += correction * dh.clip(0) / np.maximum(dist, 1e-7)
    return True


def correct_vessel(
    vertices: Points,
    faces: Faces,
    observations: Iterable[VesselObservation],
    *,
    seed: int = 0,
    excluded: Iterable[int] = (),
) -> VesselCorrection | None:
    """Fit a handled shell without modifying the source mesh or resizing the grip.

    Exclude registration frames before fitting. Return None to keep the source
    if geometry, disjoint temporal support or triangle orientation checks fail.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    surface = sample_mesh_surface(vertices, faces, 65536, seed)
    if np.linalg.matrix_rank(surface - surface.mean(0)) < 3:
        return None
    vessel = fit_vessel(surface)
    if vessel is None:
        return None
    radius = vessel.diameter / 2
    prior = vessel.height / radius
    fit = _fit(observations, prior, excluded)
    if fit is None:
        return None
    depth, curve, side, train, held = fit
    q = (vertices - vessel.center) @ vessel.axes / radius
    q[:, 2] = prior / 2 - q[:, 2]
    frame = _circularize(q, faces, prior, side)
    if frame is None:
        return None
    origin, scale = frame
    # Keep the in-memory fit consistent with restarting from the circularized
    # PLY (float32 coordinates) and its normalized rim-frame metadata.
    q[:, :2] += origin[:2]
    q[:, 2] = prior / 2 - q[:, 2]
    circular = (q @ vessel.axes.T * radius + vessel.center).astype(np.float32)
    origin = np.round(origin, 8)
    origin[2] = prior / 2 - origin[2]
    q = ((circular - vessel.center) @ vessel.axes / radius - origin) * _DOWN / scale
    grip_x = q[:, 0].copy()
    if not _round_base(q, depth, curve):
        return None
    center = vessel.center + origin @ vessel.axes.T * radius
    radius *= scale
    out = (q * _DOWN * radius) @ vessel.axes.T + center

    def normals(x: Points) -> Points:
        i, j, k = x[faces].transpose(1, 0, 2)
        return np.cross(j - i, k - i)

    old = normals(vertices)
    if not np.isfinite(out).all() or np.any(np.sum(old * normals(out), axis=1) <= 0):
        return None
    return VesselCorrection(
        out, center, vessel.axes, radius, depth, curve, train, held, grip_x
    )
