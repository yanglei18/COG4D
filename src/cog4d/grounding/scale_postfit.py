"""Optional shared scale and object-center refinement from input-camera observations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from cog4d.completion.axis_refinement import (
    _FIT_COUNT,
    _NORMALS,
    Frame,
    Points,
    _edges,
    _errors,
)
from cog4d.grounding.models import PoseState


@dataclass(frozen=True, slots=True)
class ScaleCenterFit:
    accepted: bool
    reason: str
    train: tuple[int, ...]
    valid: tuple[int, ...]
    before: float | None = None
    after: float | None = None
    wins: int = 0
    factor: float = 1.0
    correction: tuple[float, float, float] = (0.0, 0.0, 0.0)


def fit_scale_center(cloud: Points, frames: Iterable[Frame]) -> ScaleCenterFit:
    """Supply 32768 scaled canonical samples and (frame index, camera points, R, t).

    Camera coordinates are cloud @ R.T + t. Both point sets use scene units.
    Fit even ten-frame blocks and test odd blocks on disjoint surface samples.
    The returned factor and offset describe the proposal even if validation fails.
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
        if not np.isfinite(observed).all() or observed[:, 2].min() <= 0:
            raise ValueError("Expected finite positive-depth camera points")
        if translation.shape != (3,):
            raise ValueError("Expected translation of shape (3,)")
        PoseState(rotation, translation)
        (valid if (index // 10) % 2 else train).append(frame)
    fit_ids = tuple(r[0] for r in train)
    valid_ids = tuple(r[0] for r in valid)
    insufficient = ScaleCenterFit(False, "insufficient_support", fit_ids, valid_ids)
    if min(len(train), len(valid)) < 10:
        return insufficient
    x = cloud[:_FIT_COUNT]
    center = x.mean(0)
    size = float(np.linalg.norm(x - center, axis=1).mean())
    if not np.isfinite(size) or size <= 0 or not np.ptp(x, axis=0).any():
        return ScaleCenterFit(False, "unusable_geometry", fit_ids, valid_ids)
    q = (x - center) / size
    records = []
    for _, obs, R, t in train:
        if (x @ R[2] + t[2]).min() <= 0.1 * size:
            continue
        planes = np.column_stack((_NORMALS, -_edges(obs)))
        normals = planes @ R
        plane_offset = planes @ (t + R @ center) / size
        samples = ((obs[:512] - t) @ R - center) / size
        # Uniform scale and translation preserve the order of all projection extrema.
        proj = q[:4096] @ normals.T
        support = np.partition(proj, -24, axis=0)[-24:].mean(0)
        J = np.column_stack((support, normals))
        records.append((J, -plane_offset - support, samples))
    if len(records) < 10:
        return insufficient
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    tree = cKDTree(q)
    reg = np.diag([0.018 * 3, 0.04, 0.04, 0.04]) * len(records)
    beta = np.zeros(4)
    for _ in range(8):
        H = reg.copy()
        rhs = -reg @ beta
        scale = 1 + beta[0]
        for J, obs, samples in records:
            residual = obs - J @ beta
            weights = np.minimum(1, 0.06 / np.maximum(abs(residual), 1e-8)) / len(J)
            H += J.T @ (weights[:, None] * J)
            rhs += J.T @ (weights * residual)

            distance, idx = tree.query((samples - beta[1:]) / scale)
            distance *= scale
            dirs = (samples - q[idx] * scale - beta[1:]) / np.maximum(
                distance[:, None], 1e-8
            )
            J2 = np.column_stack(((q[idx] * dirs).sum(1), dirs))
            weights = np.minimum(1, 0.05 / np.maximum(distance, 1e-8)) / len(samples)
            H += J2.T @ (weights[:, None] * J2)
            rhs += J2.T @ (weights * distance)
        step = np.linalg.solve(H, rhs)
        beta += 0.8 * step
        beta[0] = np.clip(beta[0], -0.25, 0.35)
        beta[1:] = np.clip(beta[1:], -0.22, 0.22)
        if np.linalg.norm(step) < 1e-4:
            break
    factor = 1 + beta[0]
    correction = beta[1:] * size - center * beta[0]
    test = cloud[_FIT_COUNT:]
    old = _errors(test, valid, size).sum(1)
    new = _errors(test * factor + correction, valid, size).sum(1)
    before, after = float(np.median(old)), float(np.median(new))
    wins = int((new < old).sum())
    accept = after < 0.95 * before and 3 * wins >= 2 * len(valid)
    return ScaleCenterFit(
        accept,
        "accepted" if accept else "validation_failed",
        fit_ids,
        valid_ids,
        before,
        after,
        wins,
        float(factor),
        (float(correction[0]), float(correction[1]), float(correction[2])),
    )


def apply_scale_center(
    scale: float, poses: Mapping[int, PoseState], fit: ScaleCenterFit
) -> tuple[float, dict[int, PoseState]]:
    """Apply an accepted object-space correction to the existing scene poses only."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite shared scale")
    if not fit.accepted:
        return scale, dict(poses)
    if not np.isfinite(fit.factor) or fit.factor <= 0:
        raise ValueError("Expected a positive finite scale factor")
    offset = np.asarray(fit.correction)
    return scale * fit.factor, {
        i: PoseState(p.rotation, p.translation + p.rotation @ offset)
        for i, p in poses.items()
    }
