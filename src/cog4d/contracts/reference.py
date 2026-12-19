"""Persisted reference-selection candidates and terminal decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral, Real

import numpy as np

from cog4d.contracts.serialization import ContractError, JsonContract


class ReferencePolicy(StrEnum):
    COG4D_QUALITY = "cog4d_quality"
    COG4D_STABLE = "cog4d_stable"
    COG4D_SILHOUETTE = "cog4d_silhouette"
    COG4D_SILHOUETTE_FALLBACK = "cog4d_silhouette_fallback"
    SAM4D_COMPAT = "sam4d_compat"


class ReferenceStatus(StrEnum):
    SELECTED = "selected"
    REJECTED = "rejected"
    FAILED = "failed"


def _canonical_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer")
    return int(value)


def _canonical_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class ReferenceCandidate(JsonContract):
    frame_id: str
    frame_index: int
    accepted: bool
    valid_support: int
    valid_ratio: float
    excluded_overlap: float
    border_truncated: bool
    mask_pixels: int = 0
    geometry_valid_support: int = 0
    confidence_valid_support: int | None = None
    border_band_ratio: float = 0.0
    bbox_touched_sides: tuple[str, ...] = ()
    suppressed: bool = False
    mask_available: bool = True
    pointmap_available: bool = True
    shape_matches: bool = True
    reason_code: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        for name in ("valid_support", "mask_pixels", "geometry_valid_support"):
            object.__setattr__(self, name, _canonical_int(getattr(self, name), name))
        if self.confidence_valid_support is not None:
            object.__setattr__(
                self,
                "confidence_valid_support",
                _canonical_int(
                    self.confidence_valid_support, "confidence_valid_support"
                ),
            )
        for name in ("valid_ratio", "excluded_overlap", "border_band_ratio"):
            object.__setattr__(self, name, _canonical_float(getattr(self, name), name))
        object.__setattr__(self, "bbox_touched_sides", tuple(self.bbox_touched_sides))
        if not self.frame_id or self.frame_index < 0 or self.valid_support < 0:
            raise ContractError("invalid reference candidate identity or support")
        counts = (
            self.mask_pixels,
            self.geometry_valid_support,
            self.confidence_valid_support,
        )
        if any(value is not None and value < 0 for value in counts):
            raise ContractError("reference support counts must be non-negative")
        for name in ("valid_ratio", "excluded_overlap", "border_band_ratio"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ContractError(f"reference {name} must be in [0, 1]")
        valid_sides = {"left", "right", "top", "bottom"}
        if not set(self.bbox_touched_sides).issubset(valid_sides):
            raise ContractError("bbox_touched_sides contains an unknown side")
        if not self.accepted and not self.reason_code:
            raise ContractError("rejected reference candidates require a reason_code")


@dataclass(frozen=True, slots=True)
class ReferenceDecision(JsonContract):
    track_id: int
    track_uid: str
    policy: ReferencePolicy
    status: ReferenceStatus
    candidates: tuple[ReferenceCandidate, ...]
    preferred_reference_frame: str | None = None
    preferred_reference_index: int | None = None
    actual_reference_frame: str | None = None
    actual_reference_index: int | None = None
    ordered_eligible_frame_ids: tuple[str, ...] = ()
    reason_code: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(
            self,
            "ordered_eligible_frame_ids",
            tuple(self.ordered_eligible_frame_ids),
        )
        try:
            object.__setattr__(self, "policy", ReferencePolicy(self.policy))
            object.__setattr__(self, "status", ReferenceStatus(self.status))
        except ValueError as error:
            raise ContractError("unsupported reference policy or status") from error
        if self.track_id < 0 or not self.track_uid:
            raise ContractError("invalid reference-decision track identity")
        frame_ids = tuple(candidate.frame_id for candidate in self.candidates)
        frame_indices = tuple(candidate.frame_index for candidate in self.candidates)
        if len(frame_ids) != len(set(frame_ids)) or len(frame_indices) != len(
            set(frame_indices)
        ):
            raise ContractError("reference candidates require unique frames")
        if frame_indices != tuple(sorted(frame_indices)):
            raise ContractError("reference candidates must be in ascending frame order")
        if (
            self.status is ReferenceStatus.SELECTED
            and not self.preferred_reference_frame
        ):
            raise ContractError("selected decisions require preferred_reference_frame")
        if self.status is ReferenceStatus.SELECTED:
            accepted_ids = {
                candidate.frame_id
                for candidate in self.candidates
                if candidate.accepted
            }
            if self.preferred_reference_frame not in accepted_ids:
                raise ContractError("preferred reference must be an accepted candidate")
        if self.preferred_reference_index is not None:
            object.__setattr__(
                self,
                "preferred_reference_index",
                _canonical_int(
                    self.preferred_reference_index, "preferred_reference_index"
                ),
            )
        if self.actual_reference_index is not None:
            object.__setattr__(
                self,
                "actual_reference_index",
                _canonical_int(self.actual_reference_index, "actual_reference_index"),
            )
        by_id = {candidate.frame_id: candidate for candidate in self.candidates}
        for frame_id, frame_index, name in (
            (
                self.preferred_reference_frame,
                self.preferred_reference_index,
                "preferred",
            ),
            (self.actual_reference_frame, self.actual_reference_index, "actual"),
        ):
            if frame_id is not None and frame_id not in by_id:
                raise ContractError(f"{name} reference is not a candidate")
            if frame_index is not None and (
                frame_id is None or by_id[frame_id].frame_index != frame_index
            ):
                raise ContractError(f"{name} reference frame/index do not match")
        eligible_ids = self.ordered_eligible_frame_ids
        accepted_ids = {item.frame_id for item in self.candidates if item.accepted}
        if len(eligible_ids) != len(set(eligible_ids)) or not set(
            eligible_ids
        ).issubset(accepted_ids):
            raise ContractError(
                "ordered eligible frames must be unique accepted candidates"
            )
        if eligible_ids and eligible_ids[0] != self.preferred_reference_frame:
            raise ContractError("preferred reference must lead ordered eligible frames")
        if self.status is not ReferenceStatus.SELECTED and not self.reason_code:
            raise ContractError("rejected/failed decisions require a reason_code")
