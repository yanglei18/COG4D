"""Observed scene support for an object-complete rendering."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


def context_mask(
    camera_xyz: NDArray[np.floating],
    confidence: NDArray[np.floating],
    rendered_masks: Iterable[NDArray[np.bool_]],
    *,
    min_confidence: float,
) -> NDArray[np.bool_]:
    """Keep the visible environment and any unmodelled foreground.

    Pass only masks whose tracks have a rendered pose at this instant.
    In particular a tracked but ungrounded object keeps its visible points.
    """
    if camera_xyz.ndim != 3 or camera_xyz.shape[-1] != 3:
        raise ValueError("Expected an H x W x 3 camera pointmap")
    if confidence.shape != camera_xyz.shape[:2]:
        raise ValueError("Confidence and pointmap grids differ")
    if not np.isfinite(min_confidence):
        raise ValueError("Confidence threshold must be finite")
    keep = np.isfinite(camera_xyz).all(axis=-1) & (camera_xyz[..., 2] > 0)
    keep &= np.isfinite(confidence) & (confidence >= min_confidence)
    for mask in rendered_masks:
        if mask.shape != keep.shape or mask.dtype != np.bool_:
            raise ValueError("Expected an aligned boolean mask per rendered track")
        keep &= ~mask
    return keep


def project_context(
    xyz: NDArray[np.floating],
    colors: NDArray[np.uint8],
    *,
    intrinsics: tuple[float, float, float, float],
    size: tuple[int, int],
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """Project camera-space samples into a color image and nearest-depth buffer.

    Intrinsics are (fx, fy, cx, cy) in output pixels, size is (width, height).
    Infinite depth marks unobserved pixels, including any disocclusions.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3 or colors.shape != xyz.shape:
        raise ValueError("Expected paired N x 3 positions and colors")
    width, height = size
    fx, fy, cx, cy = intrinsics
    if min(width, height, fx, fy) <= 0 or not np.isfinite(intrinsics).all():
        raise ValueError("Invalid camera or image dimensions")
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    x, y, z = xyz[valid].T
    u = np.floor(x / z * fx + cx + 0.5)
    v = np.floor(y / z * fy + cy + 0.5)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pixels = v[inside].astype(np.intp) * width + u[inside].astype(np.intp)
    depth = np.full(width * height, np.inf, dtype=np.float32)
    z = z[inside].astype(np.float32)
    np.minimum.at(depth, pixels, z)
    front = z == depth[pixels]
    image = np.zeros((width * height, 3), dtype=np.uint8)
    image[pixels[front]] = colors[valid][inside][front]
    return image.reshape(height, width, 3), depth.reshape(height, width)


def context_spacing(depth: NDArray[np.floating], *, max_spacing: float = 4.0) -> float:
    """Estimate the projected sample pitch for point splats, in pixels.

    Use occupied tiles so cropping, disocclusion and masking large objects do
    not brighten unrelated surfaces. The cap limits bleed across sparse gaps.
    """
    if depth.ndim != 2 or not np.isfinite(max_spacing) or max_spacing < 1:
        raise ValueError("Expected a depth image and a finite spacing cap >= 1")
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return 1.0
    tile = 16
    y, x = (np.arange(0, n, tile) for n in valid.shape)
    cells = np.add.reduceat(np.add.reduceat(valid, y, axis=0), x, axis=1)
    area = np.minimum(tile, valid.shape[0] - y)[:, None] * np.minimum(
        tile, valid.shape[1] - x
    )
    density = cells / area
    pitch = 1.0 / np.sqrt(np.quantile(density[density > 0], 0.7))
    return min(float(pitch), max_spacing)
