"""Fit one scale and an optional canonical aspect correction from mask spans."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_mask import _NORMALS, _rim
from cog4d.grounding.visible_track import VisibleFrame

Points = NDArray[np.float64]
Factors = tuple[float, float, float]
_IDENTITY: Factors = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class SilhouetteFit:
    factors: Factors
    isotropic: float
    proposal: Factors
    train_count: int
    validation_count: int
    decision: str
    errors: dict[str, float]
    wins: dict[str, int]


def _spans(points: Points) -> Points:
    u = (points[:, :2] / points[:, 2:]) @ _NORMALS[:16].T
    # Two robust tangents per direction. Their difference cancels image shifts.
    n = int(0.005 * (len(points) - 1))
    e = np.partition(u, (n, len(points) - n - 1), axis=0)
    return np.asarray(e[-n - 1] - e[n], dtype=float)


def _vector(x: Points) -> Factors:
    return (float(x[0]), float(x[1]), float(x[2]))


def _models(
    surface: Points, frames: list[tuple[PoseState, Points]]
) -> tuple[float, Points]:
    # Linearize log image width around the original shape. Each frame supplies
    # the same number of equations even if the object fills the image.
    jac, rhs = [], []
    for pose, data in frames:
        x = surface @ pose.rotation.T + pose.translation
        w = _spans(x)
        obs = _spans(data)
        if np.min(w) <= 0 or np.min(obs) <= 0:
            continue
        slopes = []
        for k in range(3):
            dx = 0.02 * surface[:, k, None] * pose.rotation[:, k]
            slopes.append((_spans(x + dx) - _spans(x - dx)) / (0.04 * w))
        jac.append(np.column_stack(slopes))
        rhs.append(np.log(obs / w))
    if len(rhs) < 10:
        return 1.0, np.ones(3)
    a, b = np.vstack(jac), np.concatenate(rhs)
    # Huber IRLS limits the influence of masks cut off by an occluder.
    limit = np.log(1.35)
    iso = float(np.clip(np.median(b), -limit, limit))
    residual = b - a.sum(axis=1) * iso
    reg = 0.02 * len(b) * np.eye(3)
    offset = np.zeros(3)
    for _ in range(6):
        weight = 0.06 / np.maximum(np.abs(residual - a @ offset), 0.06)
        atw = a.T * weight
        offset = np.linalg.solve(atw @ a + reg, atw @ residual)
    offset -= np.mean(offset)
    # Shape and global scale have distinct roles. Preserve relative volume.
    ratio = min(np.log(1.15), limit - abs(iso))
    offset *= min(1.0, ratio / max(1e-10, float(np.max(np.abs(offset)))))
    return float(np.exp(iso)), np.exp(iso + offset)


def fit_silhouette(
    scaled_surface: Points,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    *,
    seed: int = 0,
) -> SilhouetteFit:
    """Use single-camera points only. Never create a pose for an unseen frame.

    The input surface is area-sampled around the canonical origin at the
    current shared scale. Apply the returned factors to its coordinate axes
    before rotation, without moving the pose origins. Even ten-frame blocks
    fit a proposal, odd blocks validate it at the supplied fixed poses.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    v = np.asarray(scaled_surface, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 6144 or not np.isfinite(v).all():
        raise ValueError("expected at least 6144 finite scaled surface samples")
    if not set(frames).issubset(poses) or any(i < 0 for i in poses):
        raise ValueError("frame must have a nonnegative pose index")
    size = float(np.sqrt(np.var(v, axis=0).sum()))
    if size <= 1e-12:
        raise ValueError("degenerate surface")
    order = np.random.default_rng(seed).permutation(len(v))
    train, valid = v[order[:2048]], v[order[2048:6144]]
    depth_limit = 1.35 * np.max(np.linalg.norm(v, axis=1))
    groups: list[list[tuple[PoseState, Points]]] = [[], []]
    for i in sorted(frames):
        frame, pose = frames[i], poses[i]
        t = np.asarray(frame.world_from_camera, dtype=float)
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
        ):
            raise ValueError("invalid camera transform")
        a = t[:3, :3]
        u, _, vt = np.linalg.svd(a)
        r = u @ vt
        if np.linalg.norm(a - r) >= 1e-4 or np.linalg.det(r) <= 0:
            raise ValueError("expected proper camera rotation")
        p = PoseState(r.T @ pose.rotation, r.T @ (pose.translation - t[:3, 3]))
        xyz = np.asarray(frame.camera_points, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("expected camera XYZ")
        xyz = xyz[np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)]
        if len(xyz) < 512 or p.translation[2] <= depth_limit:
            continue
        if np.linalg.norm(np.median(xyz, axis=0) - p.translation) > 2 * size:
            continue
        groups[(i // 10) % 2].append((p, xyz))
    n, m = map(len, groups)
    if min(n, m) < 10:
        return SilhouetteFit(_IDENTITY, 1.0, _IDENTITY, n, m, "sparse", {}, {})
    uniform, proposal = _models(train, groups[0])

    def errors(points: Points) -> Points:
        tree = cKDTree(points)
        result = []
        for p, obs in groups[1]:
            q = points @ p.rotation.T + p.translation
            if q[:, 2].min() <= 0:
                return np.full(m, np.inf)
            err = tree.query((obs - p.translation) @ p.rotation)[0]
            rim = np.abs(_rim(q) - _rim(obs))
            result.append(
                np.minimum(err, size).mean() + np.median(obs[:, 2]) * rim.mean()
            )
        return np.array(result)

    def better(a: Points, b: Points) -> bool:
        return bool(
            np.median(a) < 0.95 * np.median(b) and 3 * np.count_nonzero(a < b) >= 2 * m
        )

    base, iso, shape = errors(valid), errors(valid * uniform), errors(valid * proposal)
    if not all(np.isfinite(x).all() for x in (base, iso, shape)):
        return SilhouetteFit(_IDENTITY, 1.0, _IDENTITY, n, m, "depth", {}, {})
    selected = _IDENTITY
    decision = "retain"
    if better(iso, base):
        decision, selected = "scale", (uniform, uniform, uniform)
    if better(shape, base) and better(shape, iso if decision == "scale" else base):
        decision, selected = "aspect", _vector(proposal)
    losses = dict(base=base, scale=iso, aspect=shape)
    return SilhouetteFit(
        selected,
        uniform,
        _vector(proposal),
        n,
        m,
        decision,
        {k: float(np.median(x)) for k, x in losses.items()},
        dict(
            scale=int(np.sum(iso < base)),
            aspect=int(np.sum(shape < base)),
            aspect_vs_scale=int(np.sum(shape < iso)),
        ),
    )
