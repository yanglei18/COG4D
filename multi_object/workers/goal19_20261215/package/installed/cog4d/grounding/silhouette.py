"""Refine a shared track scale with held-out mask silhouettes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_mask import _NORMALS, _rim
from cog4d.grounding.visible_track import VisibleFrame

Points = NDArray[np.float64]


@dataclass(frozen=True)
class SilhouetteFit:
    factor: float
    proposal: float
    train_count: int
    validation_count: int
    decision: str
    before: float | None = None
    after: float | None = None
    wins: int = 0


def _spans(points: Points) -> Points:
    u = (points[:, :2] / points[:, 2:]) @ _NORMALS[:16].T
    # Two robust tangents per direction. Their difference cancels image shifts.
    n = int(0.005 * (len(points) - 1))
    e = np.partition(u, (n, len(points) - n - 1), axis=0)
    return np.asarray(e[-n - 1] - e[n], dtype=float)


def _estimate(surface: Points, frames: list[tuple[PoseState, Points]]) -> float:
    # Each frame supplies the same 16 widths regardless of mask area.
    ratios = []
    for pose, data in frames:
        w = _spans(surface @ pose.rotation.T + pose.translation)
        obs = _spans(data)
        if np.min(w) > 0 and np.min(obs) > 0:
            ratios.append(np.log(obs / w))
    if len(ratios) < 10:
        return 1.0
    limit = np.log(1.35)
    return float(np.exp(np.clip(np.median(ratios), -limit, limit)))


def fit_silhouette(
    scaled_surface: Points,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    *,
    seed: int = 0,
) -> SilhouetteFit:
    """Use single-camera points only. Never create a pose for an unseen frame.

    The input surface is area-sampled around the canonical origin at the
    current shared scale. Multiply that scale by the returned factor,
    keeping all canonical geometry and pose origins fixed. Even ten-frame blocks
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
        return SilhouetteFit(1.0, 1.0, n, m, "sparse")
    proposal = _estimate(train, groups[0])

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

    base, update = errors(valid), errors(valid * proposal)
    if not np.isfinite(base).all() or not np.isfinite(update).all():
        return SilhouetteFit(1.0, 1.0, n, m, "depth")
    before, after = float(np.median(base)), float(np.median(update))
    wins = int(np.count_nonzero(update < base))
    accepted = after < 0.95 * before and 3 * wins >= 2 * m
    return SilhouetteFit(
        proposal if accepted else 1.0,
        proposal,
        n,
        m,
        "scale" if accepted else "retain",
        before,
        after,
        wins,
    )
