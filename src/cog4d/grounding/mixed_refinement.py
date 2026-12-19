"""Reconcile feature and mask pose estimates at a single track scale."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.dense_refinement import refine_dense_track
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame


@dataclass(frozen=True)
class MixedRefinement:
    """World poses, including centroid-preserving updates without a dense fit."""

    shared_scale: float
    poses: dict[int, PoseState]
    fitted: tuple[int, ...]


def refine_mixed_track(
    surface: NDArray[np.float64],
    scales: Mapping[int, float],
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    *,
    depth_factor: float = 1.0,
    reference_scale: float | None = None,
    neighbor_refit: bool = False,
) -> MixedRefinement | None:
    """Refit initialized poses from the same canonical mesh using one camera.

    Supply unscaled surface samples and initial world poses from feature
    matching or mask alignment. Their scales already include depth_factor.
    Camera points in frames must be in the original camera units. For frames
    lacking usable points, preserve the original world centroid and rotation.
    An explicit render scale initializes the fit in raw camera units without
    replacing any of the scales used to preserve those centroids.
    No poses are synthesized. None indicates insufficient support and leaves
    the original solution untouched.
    """
    if set(scales) != set(poses) or any(i < 0 for i in poses):
        raise ValueError("expected one scale per initialized frame")
    if not set(frames).issubset(poses):
        raise ValueError("unexpected frame without an initial pose")
    if not np.isfinite(depth_factor) or depth_factor <= 0:
        raise ValueError("expected positive depth factor")
    if not poses:
        return None
    values = np.array(list(scales.values()), dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("expected positive finite scales")
    initial = (
        float(np.median(values)) / depth_factor
        if reference_scale is None
        else reference_scale
    )
    fit = refine_dense_track(
        surface,
        initial,
        poses,
        frames,
        depth_factor=depth_factor,
        neighbor_refit=neighbor_refit,
    )
    if not fit.poses:
        return None

    center = np.asarray(surface, dtype=float).mean(axis=0)
    result = fit.poses.copy()
    for i, pose in poses.items():
        if i in result:
            continue
        shift = pose.rotation @ center * (scales[i] - fit.shared_scale)
        result[i] = PoseState(pose.rotation, pose.translation + shift)
    return MixedRefinement(fit.shared_scale, result, tuple(sorted(fit.poses)))


def refine_centroids(
    surface: NDArray[np.float64],
    fit: MixedRefinement,
    timestamps: Mapping[int, float],
) -> tuple[MixedRefinement, int]:
    """Denoise world-space surface centroids after dense fitting.

    Penalize displacement from the fitted centers and changes in velocity
    with separate Huber losses. Distances are relative to twice the RMS
    radius, and time is measured in median observation intervals. A fixed
    budget of reweighting steps gives a bounded-cost postprocessing pass.
    Never synthesize a missing pose or move an unfitted sparse observation.
    """
    from scipy.linalg import solveh_banded  # type: ignore[import-untyped]

    ids = sorted(fit.fitted)
    if len(ids) < 4:
        return fit, 0
    dt = np.diff([timestamps[i] for i in ids])
    if not np.isfinite(dt).all() or (dt <= 0).any():
        raise ValueError("expected strictly increasing finite timestamps")
    samples = np.asarray(surface, dtype=float) * fit.shared_scale
    center = samples.mean(axis=0)
    span = 2.0 * float(np.sqrt(np.var(samples, axis=0).sum()))
    if not np.isfinite(span) or span <= 0:
        raise ValueError("expected a finite nondegenerate surface")
    raw = np.stack([
        fit.poses[i].rotation @ center + fit.poses[i].translation for i in ids
    ])
    dt = dt / np.median(dt)
    a, c = 1.0 / dt[:-1], 1.0 / dt[1:]
    b = -a - c
    data, motion = 0.02 * span, 0.01 * span
    x = raw
    steps = 0
    for _ in range(64):
        steps += 1
        dv = a[:, None] * x[:-2] + b[:, None] * x[1:-1] + c[:, None] * x[2:]
        w = 1.0 / np.maximum(np.linalg.norm(x - raw, axis=1) / data, 1.0)
        q = (data / motion) ** 2 / np.maximum(np.linalg.norm(dv, axis=1) / motion, 1.0)
        # Lower bands of diag(w) + D.T @ diag(q) @ D. D has rows (a,b,c).
        band = np.zeros((3, len(ids)))
        band[0] = w
        band[0, :-2] += q * a * a
        band[0, 1:-1] += q * b * b
        band[0, 2:] += q * c * c
        band[1, :-2] += q * a * b
        band[1, 1:-1] += q * b * c
        band[2, :-2] += q * a * c
        try:
            y = solveh_banded(band, w[:, None] * (raw - raw[0]), lower=True) + raw[0]
        except np.linalg.LinAlgError:
            return fit, 0
        if not np.isfinite(y).all():
            return fit, 0
        change = np.linalg.norm(y - x, axis=1).max()
        x = y
        if change < 1e-5 * span:
            break
    poses = fit.poses.copy()
    for i, offset in zip(ids, x - raw, strict=True):
        pose = poses[i]
        poses[i] = PoseState(pose.rotation, pose.translation + offset)
    return MixedRefinement(fit.shared_scale, poses, fit.fitted), steps
