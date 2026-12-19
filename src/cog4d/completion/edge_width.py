"""Optional single-RGB thickness estimate for a rectangular, thin completion."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.consensus import Points, _points
from cog4d.grounding.footprint import _orient


@dataclass(frozen=True)
class EdgeWidth:
    """Measured / projected thickness and the side of the visible face."""

    ratio: float
    side: int


@dataclass(frozen=True)
class ThinSurface:
    """Oriented box of area samples in the canonical coordinate system."""

    axes: Points
    center: Points
    size: Points
    ends: Points


def thin_surface(samples: Points) -> ThinSurface | None:
    x = _points(samples)
    if len(x) < 24 or np.linalg.matrix_rank(x - x.mean(0)) < 3:
        return None
    axes, center, size = _orient(x)
    if size[2] >= 0.3 * size[1] or size[1] <= 0.55 * size[0] or min(size) <= 0:
        return None
    z = (x - center) @ axes
    if np.median(abs((abs(z) * 2 / size).max(1) - 1)) >= 0.14:
        return None
    return ThinSurface(axes, center, size, np.quantile(z[:, 2], [0.025, 0.975]))


def _pixels(image: NDArray[np.uint8], uv: Points) -> Points:
    # Quantize to 1/32 pixel before bilinear interpolation, matching INTER_LINEAR.
    coord = np.rint(uv * 32).astype(np.int64)
    x, y = np.moveaxis(coord // 32, -1, 0)
    u, v = np.moveaxis(coord % 32, -1, 0)[..., None]
    total = ((32 - u) * image[y, x] + u * image[y, x + 1]) * (32 - v)
    total += ((32 - u) * image[y + 1, x] + u * image[y + 1, x + 1]) * v
    return np.asarray((total + 512) // 1024, dtype=float)


def measure_end_face(
    image: NDArray[np.uint8],
    contour: Points,
    pixel_rays: Points,
    axes: Points,
    center: Points,
    size: Points,
) -> EdgeWidth | None:
    """Measure parallel edges in one input frame.

    The camera-frame box uses major, minor, thickness axis columns. Contour
    pixels come from the predicted object silhouette. Row vectors of pixel
    centers ((u+0.5)/w, (v+0.5)/h, 1) multiplied by pixel_rays give camera rays.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB image")
    if (
        contour.ndim != 2
        or contour.shape[1] != 2
        or pixel_rays.shape != (3, 3)
        or center.shape != (3,)
        or size.shape != (3,)
        or axes.shape != (3, 3)
        or not all(
            np.isfinite(x).all() for x in (center, size, axes, contour, pixel_rays)
        )
        or min(size) <= 0
        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5)
    ):
        raise ValueError("Invalid camera or oriented box")
    h, w = image.shape[:2]
    if len(contour) < 32 or center[2] <= 0 or np.linalg.matrix_rank(pixel_rays) < 3:
        return None
    view = axes.T @ center
    if min(abs(view[[0, 2]])) / np.linalg.norm(center) < 0.33:
        return None
    side = np.sign(-view)
    p = (
        center
        + side[0] * 0.5 * size[0] * axes[:, 0]
        - side[2] * 0.5 * size[2] * axes[:, 2]
    )
    span = size[1] * axes[:, 1]
    normal = side[2] * axes[:, 2]
    inv = np.linalg.inv(pixel_rays)

    def project(x: Points) -> Points:
        v = x @ inv
        return np.asarray(v[..., :2] / v[..., 2:] * [w, h] - 0.5)

    if p[2] <= abs(span[2]) + 2 * size[2]:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        q = project(np.stack([p, p + span, p + size[2] * normal]))
    tangent = q[1] - q[0]
    length = np.linalg.norm(tangent)
    if not np.isfinite(q).all() or length < 1:
        return None
    e = np.array([-tangent[1], tangent[0]]) / length
    if np.dot(e, q[2] - q[0]) < 0:
        e = -e
    height = float((q[2] - q[0]) @ e)
    if height < 7:
        return None
    centers = p + np.linspace(-0.36, 0.36, 60)[:, None] * span
    base = project(centers)
    dist = contour[None] - base[:, None]
    along = dist @ (tangent / length)
    up = dist @ e
    boundary = np.where((abs(along) < 1.7) & (abs(up) < height), up, np.inf).min(1)
    ok = np.isfinite(boundary)
    x = np.linspace(-1, 1, len(base))
    for _ in range(4):
        if ok.sum() < 32:
            return None
        shift = np.polyval(np.polyfit(x[ok], boundary[ok], 1), x)
        ok = np.isfinite(boundary) & (abs(boundary - shift) < max(0.22 * height, 3))
    if ok.sum() < 32:
        return None
    uv = project(
        centers[None]
        + normal[None, None] * size[2] * np.arange(-20, 91)[:, None, None] / 50
    )
    uv += shift[None, :, None] * e[None, None, :]
    if not (
        np.isfinite(uv).all() and (uv >= 0).all() and (uv < [w - 1.1, h - 1.1]).all()
    ):
        return None
    pixels = _pixels(image, uv.astype("f4").astype(float))
    k = max(1, round(50.0 / height))
    edge = np.zeros(pixels.shape[:2])
    edge[k:-k] = np.linalg.norm(pixels[2 * k :] - pixels[: -2 * k], axis=2)
    profile = np.median(edge[:, ok], axis=1)
    bottom = 10 + int(np.argmax(profile[10:31]))
    lo = bottom + 16
    hi = min(bottom + 78, len(profile) - k)
    top = lo + int(np.argmax(profile[lo:hi]))
    visible = np.argmax(edge[lo:hi, ok], axis=0) + lo
    if (
        min(profile[bottom], profile[top]) <= 24
        or np.mean(abs(visible - top) <= max(k, 3)) <= 0.5
    ):
        return None

    def peak(idx: int) -> float:
        offsets = np.arange(idx - k, idx + k + 1)
        return float(np.average(offsets, weights=profile[offsets] + 1.0e-9))

    ratio = (peak(top) - peak(bottom)) / 50
    return EdgeWidth(ratio, int(side[2])) if 0.35 < ratio < 1.5 else None


def refine_thickness(
    vertices: Points, box: ThinSurface, observations: Mapping[int, EdgeWidth]
) -> Points | None:
    """Keep the dominant visible face fixed. Return None to retain the input."""
    if any(
        i < 0 or v.side not in (-1, 1) or not 0.35 < v.ratio < 1.5
        for i, v in observations.items()
    ):
        raise ValueError("Invalid edge measurement")
    train = [v for i, v in observations.items() if (i // 10) % 3 != 1]
    held = np.array([v.ratio for i, v in observations.items() if (i // 10) % 3 == 1])
    if len(train) < 12 or len(held) < 8:
        return None
    ratio = float(np.median([v.ratio for v in train]))
    side = np.sign(np.median([v.side for v in train]))
    loss = abs(held - ratio)
    old = abs(held - 1)
    if (
        not side
        or (loss < old).mean() < 0.65
        or np.median(loss) >= 0.9 * np.median(old)
    ):
        return None
    axis = box.axes[:, 2]
    face = box.ends[int(side > 0)]
    points = _points(vertices)
    delta = (points - box.center) @ axis - face
    return np.asarray(points + (delta * (ratio - 1))[:, None] * axis)


@dataclass(frozen=True, slots=True)
class EdgeFrame:
    """One input view. Camera coordinates equal scale * R @ canonical + t."""

    index: int
    rgb: NDArray[np.uint8]
    contour: Points
    pixel_rays: Points
    rotation: Points
    translation: Points


@dataclass(frozen=True, slots=True)
class ThicknessUpdate:
    """One replacement vertex array and its per-frame RGB evidence."""

    vertices: Points
    observations: Mapping[int, EdgeWidth]


def refine_track_thickness(
    vertices: Points,
    surface: Points,
    frames: Iterable[EdgeFrame],
    *,
    shared_scale: float,
    completion_frames: Collection[int],
) -> ThicknessUpdate | None:
    """Refine a thin mesh after grounding. Return None to keep the original.

    Use unscaled canonical vertices and area samples. Stream cam1 RGB frames
    with the predicted contour, camera-from-object rotation and translation
    in scene units. Supply the indices of frames used for completion. Indices
    refer to the original sequence, including gaps, for the held-block check.
    A successful update preserves vertex order, faces and colors. Refit poses
    to the updated mesh separately.
    """
    if not np.isfinite(shared_scale) or shared_scale <= 0:
        raise ValueError("Expected positive finite shared scale")
    skip = set(completion_frames)
    if any(i < 0 for i in skip):
        raise ValueError("Invalid completion frame index")
    box = thin_surface(surface)
    if box is None:
        return None
    measurements: dict[int, EdgeWidth] = {}
    seen: set[int] = set()
    for frame in frames:
        i = frame.index
        if i in skip:
            continue
        if i < 0 or i in seen:
            raise ValueError("Expected unique nonnegative frame indices")
        seen.add(i)
        rotation, translation = frame.rotation, frame.translation
        if (
            rotation.shape != (3, 3)
            or translation.shape != (3,)
            or not np.isfinite(rotation).all()
            or not np.isfinite(translation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError("Invalid camera-from-object pose")
        width = measure_end_face(
            frame.rgb,
            frame.contour,
            frame.pixel_rays,
            rotation @ box.axes,
            rotation @ box.center + translation / shared_scale,
            box.size,
        )
        if width is not None:
            measurements[i] = width
    refined = refine_thickness(vertices, box, measurements)
    return None if refined is None else ThicknessUpdate(refined, measurements)
