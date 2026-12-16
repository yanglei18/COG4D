"""Optional bounded denoising for meshes with near-spherical surface support."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]


@dataclass(frozen=True)
class SphereFit:
    center: tuple[float, float, float]
    radius: float
    axis_ratio: float
    median_error: float
    p95_error: float
    eligible: bool


def project_round_surface(
    vertices: Points, surface_samples: Points
) -> tuple[Points, SphereFit]:
    """Fit on area-uniform samples, then return candidate vertices and diagnostics.

    Use the original faces, colors, scale and trajectory. A positive shape test
    only allows a candidate. Independently validate it against visible points.
    """
    v = np.asarray(vertices, dtype=np.float64)
    x = np.asarray(surface_samples, dtype=np.float64)
    for points in (v, x):
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected finite, nonempty XYZ points")
    if len(x) < 128:
        raise ValueError("At least 128 area-uniform samples are required")
    # Median initialization and Cauchy weights limit the effect of isolated spikes.
    center = np.median(x, axis=0)
    radius = float(np.median(np.linalg.norm(x - center, axis=1)))
    for _ in range(12):
        if radius <= 0 or not np.isfinite(radius):
            raise ValueError("Degenerate sphere radius")
        delta = x - center
        lengths = np.linalg.norm(delta, axis=1)
        unit = delta / np.maximum(lengths[:, None], 1e-12 * radius)
        residual = lengths - radius
        weights = 1 / np.sqrt(1 + (residual / (0.05 * radius)) ** 2)
        design = np.column_stack((unit, np.ones(len(x))))
        step, _, rank, _ = np.linalg.lstsq(
            design * weights[:, None], residual * weights, rcond=None
        )
        if rank < 4:
            raise ValueError("Degenerate surface samples")
        center += step[:3]
        radius += float(step[3])
        if np.linalg.norm(step) < 1e-7 * radius:
            break
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Degenerate sphere radius")
    delta = (x - center) / radius
    errors = np.abs(np.linalg.norm(delta, axis=1) - 1)
    median, p95 = np.quantile(errors, [0.5, 0.95])
    core = delta[errors <= p95]
    _, axes = np.linalg.eigh(core.T @ core)
    low, high = np.quantile(core @ axes, [0.01, 0.99], axis=0)
    spans = high - low
    ratio = float(spans.max() / max(spans.min(), 1e-12))
    eligible = bool(
        median <= 0.04
        and p95 <= 0.12
        and ratio <= 1.18
        and low.max() < -0.75
        and high.min() > 0.75
    )
    fit = SphereFit(
        (float(center[0]), float(center[1]), float(center[2])),
        radius,
        ratio,
        float(median),
        float(p95),
        eligible,
    )
    if not eligible:
        return v.copy(), fit
    rays = v - center
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    shift = np.clip(0.5 * (radius - norms), -0.05 * radius, 0.05 * radius)
    return v + shift * rays / np.maximum(norms, radius * 1e-12), fit
