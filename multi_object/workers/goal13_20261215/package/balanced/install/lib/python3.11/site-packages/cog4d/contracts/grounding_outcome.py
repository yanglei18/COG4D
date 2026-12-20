"""Auditable outcomes for every completed object attempted by grounding."""

from __future__ import annotations

from dataclasses import dataclass

from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import ContractError, JsonContract


@dataclass(frozen=True, slots=True)
class GroundingTrackOutcome(JsonContract):
    """Eligible frames pass count preflight; supported frames survive the solver.

    Zero supported frames/iterations on solver_error mean no solution was
    returned, not that the solver performed zero internal work.
    """

    sequence_id: str
    track_id: int
    track_uid: str
    status: str
    reason_code: str
    message: str
    eligible_frame_count: int
    supported_frame_count: int
    iterations: int

    def __post_init__(self) -> None:
        if not self.sequence_id or self.sequence_id.strip() != self.sequence_id:
            raise ContractError("grounding outcome requires a sequence identity")
        validate_path_component(self.track_uid, "track_uid")
        for name in (
            "track_id",
            "eligible_frame_count",
            "supported_frame_count",
            "iterations",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractError(
                    f"grounding outcome {name} must be a non-negative integer"
                )
        if not self.message or self.message.strip() != self.message:
            raise ContractError(
                "grounding outcome requires a non-empty trimmed message"
            )
        if self.supported_frame_count > self.eligible_frame_count:
            raise ContractError("grounding outcome support exceeds eligible frames")
        expected_status = {
            "grounded": "success",
            "no_eligible_support": "failed",
            "solver_error": "failed",
            "not_converged": "failed",
        }.get(self.reason_code)
        if expected_status is None or self.status != expected_status:
            raise ContractError("grounding outcome status/reason_code disagree")
        if self.reason_code in {"grounded", "not_converged"}:
            if self.supported_frame_count < 1 or self.iterations < 1:
                raise ContractError(
                    "solved grounding outcome requires support and iterations"
                )
        elif self.supported_frame_count or self.iterations:
            raise ContractError(
                "unsolved grounding outcome cannot report solved support/iterations"
            )
        if self.reason_code == "no_eligible_support" and self.eligible_frame_count:
            raise ContractError("no-support outcome cannot report eligible frames")
        if self.reason_code == "solver_error" and not self.eligible_frame_count:
            raise ContractError("solver-error outcome requires eligible input")
