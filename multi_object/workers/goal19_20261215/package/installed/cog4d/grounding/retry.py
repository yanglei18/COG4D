"""Fit a missing observation against a frozen shared-scale trajectory."""

from __future__ import annotations

import numpy as np

from cog4d.contracts.grounding import GroundedTrack
from cog4d.full_config import GroundingConfig
from cog4d.grounding.geometry import residuals, robust_rigid_fit
from cog4d.grounding.models import (
    GroundingObservationSolution,
    HypothesisData,
    TrackGroundingSolution,
)
from cog4d.grounding.optimizer import (
    _normalized_huber,
    _observation_solution,
    _validate_and_group,
)


def retry_missing_observation(
    track: GroundedTrack | TrackGroundingSolution,
    hypotheses: tuple[HypothesisData, ...],
    config: GroundingConfig,
) -> GroundingObservationSolution | None:
    """Return only a new pose, leaving the existing trajectory and scale intact.

    Supply one frame of lifted matches from the original canonical mesh. Mesh
    identity must be checked by the caller before lifting. Rank fixed-scale
    rigid fits by weighted mean Huber loss, breaking ties by candidate index.
    Return None for an occupied frame, no usable fit, or insufficient inliers
    on the winner. Inconsistent identities or timestamps raise ValueError.
    """
    if track.scale_mode != "shared" or config.scale_mode != "shared":
        raise ValueError("retry requires shared scale")
    if not hypotheses:
        return None
    first = hypotheses[0]
    for h in hypotheses:
        if (h.sequence_id, h.track_uid) != (track.sequence_id, track.track_uid):
            raise ValueError("retry hypotheses must belong to the original track")
        if (h.frame_index, h.frame_id) != (first.frame_index, first.frame_id):
            raise ValueError("retry requires one frame")
    existing = (
        track.trajectory.observations
        if isinstance(track, GroundedTrack)
        else track.observations
    )
    for obs in existing:
        if obs.frame_index == first.frame_index or obs.frame_id == first.frame_id:
            if (obs.frame_index, obs.frame_id) != (first.frame_index, first.frame_id):
                raise ValueError("retry conflicts with an existing frame identity")
            return None
        if (obs.frame_index - first.frame_index) * (
            obs.timestamp_seconds - first.timestamp_seconds
        ) <= 0:
            raise ValueError("retry timestamp conflicts with trajectory order")

    # Group before filtering so even weak candidates must agree on metadata.
    candidates = _validate_and_group(hypotheses, 0)[first.frame_index]
    scale = track.shared_scale
    best_loss = float("inf")
    best = None
    for h in candidates:
        if len(h.weights) < config.min_correspondences:
            continue
        try:
            pose = robust_rigid_fit(
                h.canonical_points, h.scene_points, h.weights, scale, config.huber_delta
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        errors = residuals(h.canonical_points, h.scene_points, scale, pose)
        loss = _normalized_huber(errors, h.weights, config.huber_delta)
        # _validate_and_group returns candidates in increasing index order.
        if loss < best_loss:
            best_loss = loss
            best = _observation_solution(h, scale, pose, config)
    if best is None or best.inlier_count < config.min_correspondences:
        return None
    return best
