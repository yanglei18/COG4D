"""Fit a shared diagonal deformation in the canonical principal frame."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]
Frame = tuple[int, Points, Points, Points]
_ANGLES = 2 * np.pi * np.arange(32) / 32
_NORMALS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=1)
_FIT_COUNT = 12288


class AxisParams(NamedTuple):
    axes: Points
    center: Points
    size: float
    delta: Points  # Three relative stretches followed by normalized translations.


@dataclass(frozen=True)
class AxisRefinement:
    accepted: bool
    reason: str
    train: tuple[int, ...]
    valid: tuple[int, ...]
    before: float | None = None
    after: float | None = None
    wins: int = 0
    params: AxisParams | None = None


def deform(vertices: Points, params: AxisParams) -> Points:
    """Apply a candidate to vertices in the same units as the scaled cloud."""
    axes, center, size, delta = params
    local = ((vertices - center) @ axes) * (1 + delta[:3]) + delta[3:] * size
    return np.asarray(local @ axes.T + center, dtype=np.float64)


def _edges(points: Points) -> Points:
    xy = points[:, :2] / points[:, 2:]
    values = xy @ _NORMALS.T
    count = max(3, int(0.006 * len(points)))
    indices = np.argpartition(values, -count, axis=0)[-count:, :]
    rim = points[indices].mean(0)
    return np.sum(_NORMALS * (rim[:, :2] / rim[:, 2:]), axis=1)


def _errors(cloud: Points, frames: list[Frame], size: float) -> Points:
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    tree = cKDTree(cloud)
    errors = []
    for _, observed, rotation, translation in frames:
        camera = cloud @ rotation.T + translation
        if np.min(camera[:, 2]) <= 0:
            errors.append([size, size])
            continue
        rim = _edges(camera[:4096]) - _edges(observed)
        distances = tree.query((observed[:1024] - translation) @ rotation)[0]
        errors.append(
            [
                np.mean(np.minimum(distances, size * 0.2)),
                np.median(observed[:, 2]) * np.mean(np.abs(rim)),
            ]
        )
    return np.array(errors)


def _solve(cloud: Points, frames: list[Frame]) -> AxisParams | None:
    from scipy.spatial import cKDTree

    center = np.mean(cloud, axis=0)
    axes = np.linalg.eigh(np.cov(cloud.T))[1][:, ::-1]
    q = (cloud - center) @ axes
    size = np.linalg.norm(q, axis=1).mean()
    if not np.isfinite(size) or size <= 0 or not np.ptp(cloud, axis=0).any():
        return None
    q = q / size
    delta = np.zeros(6)
    stats = []
    for _, observed, rotation, translation in frames:
        depth = (q @ axes.T * size + center) @ rotation[2] + translation[2]
        if np.min(depth) <= 0.1 * size:
            continue
        planes = np.column_stack([_NORMALS, -_edges(observed)])
        stats.append(
            (
                planes @ rotation @ axes,
                planes @ (translation + rotation @ center) / size,
                ((observed[:512] - translation) @ rotation - center) @ axes / size,
            )
        )
    if len(stats) < 10:
        return AxisParams(axes, center, size, delta)

    for _ in range(8):
        shifted = q * (1 + delta[:3]) + delta[3:]
        tree = cKDTree(shifted)
        matrix = np.zeros((6, 6))
        rhs = np.zeros(6)
        for planes, offset, samples in stats:
            # Robust tangent constraints from the 24 outermost samples per plane.
            projection = shifted[:4096] @ planes.T
            indices = np.argpartition(projection, -24, axis=0)[-24:]
            extremal = q[indices].mean(0)
            jac = np.column_stack((extremal * planes, planes))
            diff = -offset - np.sum(planes * extremal, axis=1) - jac @ delta
            wt = np.minimum(1, 0.06 / np.maximum(abs(diff), 1e-8)) / len(planes)
            matrix += jac.T @ (wt[:, None] * jac)
            rhs += jac.T @ (wt * diff)

            # Robust point-to-surface distances in normalized principal coordinates.
            dist, inds = tree.query(samples)
            directions = (samples - shifted[inds]) / np.maximum(dist[:, None], 1e-8)
            jac = np.column_stack([q[inds] * directions, directions])
            wt = np.minimum(1, 0.05 / np.maximum(dist, 1e-8)) / len(samples)
            matrix += jac.T @ (wt[:, None] * jac)
            rhs += jac.T @ (wt * dist)
        reg = np.diag([0.018] * 3 + [0.04] * 3) * len(stats)
        step = np.linalg.solve(matrix + reg, rhs - reg @ delta)
        delta += 0.8 * step
        delta[:3] = np.clip(delta[:3], -0.25, 0.35)
        delta[3:] = np.clip(delta[3:], -0.22, 0.22)
        if np.linalg.norm(step) < 1e-4:
            break
    return AxisParams(axes, center, size, delta)


def refine_axes(cloud: Points, frames: Iterable[Frame]) -> AxisRefinement:
    """Fit on even ten-frame blocks and validate on odd blocks and disjoint points.

    Supply 32768 ordered scaled samples and (index, camera points, R, c) with
    camera = cloud @ R.T + c. Only apply the returned candidate if accepted.
    """
    if cloud.shape != (32768, 3) or not np.isfinite(cloud).all():
        raise ValueError("Expected 32768 finite scaled 3D samples")
    train: list[Frame] = []
    valid: list[Frame] = []
    seen: set[int] = set()
    for frame in frames:
        index, observed, rotation, translation = frame
        if index < 0 or index in seen:
            raise ValueError("Expected distinct nonnegative frame indices")
        seen.add(index)
        if observed.ndim != 2 or observed.shape[1] != 3:
            raise ValueError("Expected camera points of shape (N, 3)")
        if len(observed) < 512:
            continue
        if (
            rotation.shape != (3, 3)
            or translation.shape != (3,)
            or not all(np.isfinite(x).all() for x in frame[1:])
            or np.min(observed[:, 2]) <= 0
        ):
            raise ValueError("Expected finite poses and positive-depth camera points")
        (train if index // 10 % 2 == 0 else valid).append(frame)
    fit_ids = tuple(frame[0] for frame in train)
    valid_ids = tuple(frame[0] for frame in valid)
    if min(len(train), len(valid)) < 10:
        return AxisRefinement(False, "insufficient_support", fit_ids, valid_ids)
    params = _solve(cloud[:_FIT_COUNT], train)
    if params is None:
        return AxisRefinement(False, "unusable_geometry", fit_ids, valid_ids)
    updated = deform(cloud, params)
    old = _errors(cloud[_FIT_COUNT:], valid, params.size).sum(1)
    new = _errors(updated[_FIT_COUNT:], valid, params.size).sum(1)
    before, after = float(np.median(old)), float(np.median(new))
    wins = int((new < old).sum())
    accepted = after < 0.95 * before and 3 * wins >= 2 * len(valid)
    return AxisRefinement(
        accepted,
        "accepted" if accepted else "validation_failed",
        fit_ids,
        valid_ids,
        before,
        after,
        wins,
        params,
    )
