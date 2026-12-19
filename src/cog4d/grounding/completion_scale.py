"""Optional direct grounding with the completion reference render scale."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import nextafter

import numpy as np

from cog4d.contracts import PairMatchRequest, RenderInitializationSource
from cog4d.full_config import GroundingConfig
from cog4d.grounding.geometry import (
    huber_weights,
    residuals,
    robust_similarity_fit,
    weighted_similarity_fit,
)
from cog4d.grounding.models import HypothesisData, TrackGroundingSolution


def reference_scale(
    hypotheses: tuple[HypothesisData, ...],
    requests_by_sha: Mapping[str, PairMatchRequest],
) -> float:
    """Read one common scale after checking each candidate's render identity."""
    hashes = {h.hypothesis_sha256 for h in hypotheses}
    if not hashes or len(hashes) != len(hypotheses) or hashes != set(requests_by_sha):
        raise ValueError("expected exactly one request per unique hypothesis SHA")
    scales: set[float] = set()
    candidates: set[tuple[int, int]] = set()
    for h in hypotheses:
        request = requests_by_sha[h.hypothesis_sha256]
        if not isinstance(request, PairMatchRequest):
            raise TypeError("expected PairMatchRequest values")
        identity = h.frame_index, h.candidate_index
        if (
            identity in candidates
            or request.sequence_id != h.sequence_id
            or request.track_uid != h.track_uid
            or request.frame_id != h.frame_id
            or request.frame_index != h.frame_index
            or request.candidate_index != h.candidate_index
        ):
            raise ValueError("duplicate or mismatched candidate identity")
        candidates.add(identity)
        if (
            request.render_initialization_source
            != RenderInitializationSource.COMPLETION_REFERENCE_DELTA_RECENTER
        ):
            raise ValueError("expected completion_reference_delta_recenter_v1")
        scales.add(request.render_initialization.scale)
    if len(scales) != 1:
        raise ValueError("all candidates must use one completion reference scale")
    return scales.pop()


def bidirectional_scale(
    selected: Mapping[int, HypothesisData], prior: float, config: GroundingConfig
) -> float:
    """Project the rendering scale onto each frame's directional fit interval.

    Both directions use the same robust match weights. Errors on either side
    can separate the forward slope and reciprocal reverse slope. Exact fits
    agree and override the prior. The interval is a heuristic, not a confidence
    bound. Each frame votes once, independent of its number of matches.
    """
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError("expected a finite positive render scale")
    votes: list[float] = []
    for h in selected.values():
        x, y, w = h.canonical_points, h.scene_points, h.weights
        try:
            scale, pose = robust_similarity_fit(x, y, w, config.huber_delta)
            weights = w * huber_weights(
                residuals(x, y, scale, pose), config.huber_delta
            )
            lower, _ = weighted_similarity_fit(x, y, weights)
            backward, _ = weighted_similarity_fit(y, x, weights)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        # Clipping between directional fits is invariant to the scale units.
        upper = max(lower, 1.0 / backward)
        votes.append(min(max(prior, lower), upper))
    if not votes:
        raise ValueError("no valid bidirectional scale estimates")
    estimate = np.exp(np.median(np.log(votes)))
    return float(np.clip(estimate, config.scale_min, config.scale_max))


def restrict_scale(config: GroundingConfig, scale: float) -> GroundingConfig:
    """Keep distinct bounds one floating-point step apart, inside the interval."""
    if not config.scale_min <= scale <= config.scale_max:
        raise ValueError("scale outside the configured interval")
    if scale == config.scale_max:
        return replace(config, scale_min=nextafter(scale, config.scale_min))
    return replace(
        config, scale_min=scale, scale_max=nextafter(scale, config.scale_max)
    )


def solve_with_completion_scale(
    hypotheses: tuple[HypothesisData, ...],
    config: GroundingConfig,
    requests_by_sha: Mapping[str, PairMatchRequest],
) -> TrackGroundingSolution:
    """Run the direct shared solver using the scale recorded at render time.

    Supply every candidate's original request keyed by hypothesis_sha256.
    The caller verifies artifact hashes before loading the requests. The prior
    must agree exactly across candidates, including unused views, before clipping
    to the configured bounds. Missing or inconsistent provenance raises an error.

    GroundingConfig requires distinct bounds. Restrict optimization to the prior
    and its next representable neighbor, stepping inward at the upper limit.
    """
    from cog4d.grounding.optimizer import solve_track_grounding

    if config.scale_mode != "shared" or (
        config.selection_algorithm != "direct_current_state_argmin_v1"
    ):
        raise ValueError("requires shared scale and direct_current_state_argmin_v1")
    prior = reference_scale(hypotheses, requests_by_sha)
    scale = min(max(prior, config.scale_min), config.scale_max)
    locked = restrict_scale(config, scale)
    result = solve_track_grounding(hypotheses, locked)
    if not locked.scale_min <= result.shared_scale <= locked.scale_max:
        raise RuntimeError("grounding returned a scale outside the locked interval")
    return result
