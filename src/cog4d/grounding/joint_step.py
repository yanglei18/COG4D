"""One damped Gauss-Newton step on the shared-scale trajectory objective."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cog4d.full_config import GroundingConfig
from cog4d.grounding.geometry import (
    _skew,
    huber_weights,
    rotate_points,
    rotation_exp,
    rotation_log,
)
from cog4d.grounding.models import HypothesisData, PoseState

Array = NDArray[np.float64]


def _inverse_left(phi: Array) -> Array:
    """Jacobian of log(exp(delta) exp(phi)) at delta=0, off the pi cut."""
    angle = float(np.linalg.norm(phi))
    k = _skew(phi)
    if angle < 1e-4:
        a = 1.0 / 12 + angle**2 / 720
    else:
        a = (1.0 - 0.5 * angle / np.tan(0.5 * angle)) / angle**2
    return np.eye(3) - 0.5 * k + a * (k @ k)


def _linearize(
    hypotheses: tuple[HypothesisData, ...],
    scale: float,
    poses: tuple[PoseState, ...],
    config: GroundingConfig,
) -> tuple[Array, Array, Array, float, float]:
    """Store H[i,i+j] for j=0,1,2 plus one shared fractional-scale column.

    Translation and left rotation increments are in scene axes. The scale
    derivative is s R x. Robust multipliers do not enter the denominator
    of the per-observation data term.
    """
    n = len(poses)
    blocks = np.zeros((n, 3, 6, 6))
    coupled = np.zeros((n, 6))
    rhs = np.zeros((n, 6))
    curvature = 0.0
    force = 0.0
    eye = np.eye(3)
    for i, (h, pose) in enumerate(zip(hypotheses, poses, strict=True)):
        x = scale * rotate_points(h.canonical_points, pose.rotation)
        err = x + pose.translation - h.scene_points
        robust = huber_weights(np.linalg.norm(err, axis=1), config.huber_delta)
        w = h.observation_confidence * h.weights * robust / (h.weights.sum() + 1e-12)
        moment = w @ x
        scatter = (x * w[:, None]).T @ x
        d = float(np.trace(scatter))
        a = blocks[i, 0]
        a[:3, :3] = w.sum() * eye
        a[:3, 3:] = -_skew(moment)
        a[3:, :3] = a[:3, 3:].T
        a[3:, 3:] = d * eye - scatter
        coupled[i, :3] = moment
        curvature += d
        rhs[i, :3] = -(w @ err)
        rhs[i, 3:] = -(w @ np.cross(x, err))
        force -= float(w @ np.sum(x * err, axis=1))

    if n < 3 or not (
        config.temporal_translation_weight or config.temporal_rotation_weight
    ):
        return blocks, coupled, rhs, curvature, force
    dt = np.diff([h.timestamp_seconds for h in hypotheses])
    translations = np.stack([pose.translation for pose in poses])
    v = np.diff(translations, axis=0) / dt[:, None]
    phi = np.stack(
        [
            rotation_log(poses[j + 1].rotation @ poses[j].rotation.T)
            for j in range(n - 1)
        ]
    )
    omega = phi / dt[:, None]
    left = np.stack([_inverse_left(p) for p in phi]) / dt[:, None, None]
    right = left.transpose(0, 2, 1)
    for i in range(n - 2):
        a, b = 1 / dt[i], 1 / dt[i + 1]
        for sl, residual, jac, weight, delta in (
            (
                slice(3),
                v[i + 1] - v[i],
                (a * eye, -(a + b) * eye, b * eye),
                config.temporal_translation_weight,
                config.temporal_translation_delta,
            ),
            (
                slice(3, 6),
                omega[i + 1] - omega[i],
                (right[i], -left[i] - right[i + 1], left[i + 1]),
                config.temporal_rotation_weight,
                config.temporal_rotation_delta,
            ),
        ):
            if weight == 0:
                continue
            norm = float(np.linalg.norm(residual))
            weight *= 1.0 if norm <= delta else delta / norm
            for j in range(3):
                jt = weight * jac[j].T
                rhs[i + j, sl] -= jt @ residual
                for k in range(j, 3):
                    blocks[i + j, k - j, sl, sl] += jt @ jac[k]
    return blocks, coupled, rhs, curvature, force


def _band_solve(blocks: Array, rhs: Array) -> Array:
    """Block elimination of the two upper diagonals, with multiple RHS."""
    b = blocks.copy()
    y = rhs.copy()
    n = len(b)
    for i in range(n):
        size = min(2, n - i - 1)
        col = np.concatenate([y[i], *b[i, 1 : 1 + size]], axis=1)
        sol = np.linalg.solve(b[i, 0], col)
        y[i] = sol[:, : y.shape[2]]
        for j in range(1, size + 1):
            u = b[i, j].T.copy()
            y[i + j] -= u @ y[i]
            for k in range(j, size + 1):
                start = y.shape[2] + (k - 1) * 6
                b[i + j, k - j] -= u @ sol[:, start : start + 6]
            start = y.shape[2] + (j - 1) * 6
            b[i, j] = sol[:, start : start + 6]
    for i in reversed(range(n)):
        for j in range(1, min(2, n - i - 1) + 1):
            y[i] -= b[i, j] @ y[i + j]
    return y


def joint_proposal(
    hypotheses: tuple[HypothesisData, ...],
    scale: float,
    poses: tuple[PoseState, ...],
    config: GroundingConfig,
) -> tuple[float, tuple[PoseState, ...]]:
    """Eliminate poses, bound the scale step, then back-substitute poses."""
    blocks, col, rhs, curvature, force = _linearize(hypotheses, scale, poses, config)
    diagonal = np.arange(6)
    d = blocks[:, 0, diagonal, diagonal]
    blocks[:, 0, diagonal, diagonal] += 1e-6 * np.maximum(d, 1e-12)
    try:
        sol = _band_solve(blocks, np.stack([rhs, col], axis=-1))
    except np.linalg.LinAlgError:
        return scale, poses
    y, z = sol[:, :, 0], sol[:, :, 1]
    h = (1 + 1e-6) * curvature - float(np.sum(col * z))
    if not np.isfinite(h) or h <= 0:
        return scale, poses
    ds = (force - float(np.sum(col * y))) / h
    candidate = float(np.clip(scale * (1 + ds), config.scale_min, config.scale_max))
    delta = y - z * (candidate / scale - 1)
    if not np.isfinite(delta).all():
        return scale, poses
    # Stay in the local branch when an angular residual is close to pi.
    factor = 1.0 / max(1.0, float(np.max(np.linalg.norm(delta[:, 3:], axis=1))))
    step = tuple(
        PoseState(
            rotation_exp(factor * q[3:]) @ p.rotation, p.translation + factor * q[:3]
        )
        for p, q in zip(poses, delta, strict=True)
    )
    return float(
        np.clip(
            scale + factor * (candidate - scale), config.scale_min, config.scale_max
        )
    ), step
