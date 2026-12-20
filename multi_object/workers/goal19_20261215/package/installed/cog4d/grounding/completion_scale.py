"""Optional direct grounding with the completion reference render scale."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import nextafter

from cog4d.contracts import PairMatchRequest, RenderInitializationSource
from cog4d.full_config import GroundingConfig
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
