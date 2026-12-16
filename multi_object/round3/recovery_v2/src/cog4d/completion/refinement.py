"""Estimate one bounded, volume-preserving shape correction from a whole track."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.grounding import GroundedTrack
from cog4d.grounding.models import HypothesisData

Points = NDArray[np.float64]


@dataclass(frozen=True)
class AspectRefinement:
    factors: tuple[float, float, float]
    support: int
    reason: str
    split_gains: tuple[float, ...] = ()


def _propose(slopes: Points) -> Points:
    # Shrink uncertain estimates toward the prior. Keep global scale fixed.
    log_gain = 0.5 * np.median(np.log(slopes), axis=0)
    log_gain -= log_gain.mean()
    log_gain *= min(1.0, np.log1p(0.08) / max(1e-12, np.max(np.abs(log_gain))))
    return np.asarray(np.exp(log_gain), dtype=np.float64)


def refine_aspect(
    track: GroundedTrack,
    hypotheses: Sequence[HypothesisData],
    *,
    inlier_threshold: float,
) -> AspectRefinement:
    """Use only the selected 3D correspondences. Never fit to evaluation geometry.

    Each frame contributes one slope per axis after removing translation.
    Reject updates without cross-time agreement. All poses and the single
    object scale remain unchanged. Apply factors about the canonical origin.
    """
    if not np.isfinite(inlier_threshold) or inlier_threshold <= 0:
        raise ValueError("Expected a positive finite inlier threshold")
    if track.scale_mode != "shared":
        raise ValueError("Aspect refinement requires shared scale")
    index = {h.hypothesis_sha256: h for h in hypotheses}
    if len(index) != len(hypotheses):
        raise ValueError("Duplicate hypothesis")
    samples: list[tuple[Points, Points, Points]] = []
    slopes: list[Points] = []
    for obs in track.trajectory.observations:
        h = index.get(obs.hypothesis_sha256)
        if (
            h is None
            or h.sequence_id != track.sequence_id
            or h.track_uid != track.track_uid
            or h.frame_index != obs.frame_index
            or h.frame_id != obs.frame_id
            or h.candidate_index != obs.selected_candidate_index
        ):
            raise ValueError("Mismatched selected hypothesis")
        x = h.canonical_points
        y = (h.scene_points - obs.pose.translation) @ np.asarray(obs.pose.rotation)
        residual = np.linalg.norm(y - track.shared_scale * x, axis=1)
        keep = (residual <= inlier_threshold) & (h.weights > 0)
        if keep.sum() < max(12, 0.5 * len(x)):
            continue
        w = h.weights[keep].astype(np.float64, copy=True)
        w /= w.sum()
        x, y = x[keep], y[keep] / track.shared_scale
        dx = x - w @ x
        dy = y - w @ y
        var = w @ (dx**2)
        if np.min(var) <= max(1e-12, 0.02 * np.max(var)):
            continue
        slope = (w @ (dx * dy)) / var
        if np.min(slope) < 0.5 or np.max(slope) > 2.0:
            continue
        samples.append((x, y, w))
        slopes.append(slope)
    return _cross_validate(slopes, samples)


def _cross_validate(
    slopes: Sequence[Points], samples: Sequence[tuple[Points, Points, Points]]
) -> AspectRefinement:
    identity = (1.0, 1.0, 1.0)
    n = len(slopes)
    if n < 10:
        return AspectRefinement(identity, n, "insufficient_support")
    gains = []
    mid = n // 2
    for training, validation in (
        (slopes[:mid], samples[mid:]),
        (slopes[mid:], samples[:mid]),
    ):
        factors = _propose(np.asarray(training))
        deltas = []
        for x, y, w in validation:
            before = float(w @ np.linalg.norm(x - y, axis=1))
            after = float(w @ np.linalg.norm(x * factors - y, axis=1))
            deltas.append((before - after) / max(before, 1e-12))
        gains.append(float(np.median(deltas)))
    if min(gains) <= 0.005:
        return AspectRefinement(identity, n, "insufficient_agreement", tuple(gains))
    a, b, c = _propose(np.asarray(slopes))
    return AspectRefinement((float(a), float(b), float(c)), n, "accepted", tuple(gains))
