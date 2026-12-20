"""Runtime tracking payloads and persisted track/reference contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.geometry import (
    ArrayArtifact,
    BackendProvenance,
    PointCloudArtifact,
)
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.reference import (
    ReferenceDecision,
    ReferenceStatus,
)
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    JsonValue,
    validate_schema_version,
    validate_sha256,
)

TRACK_SET_SCHEMA_VERSION = "cog4d_track_set_v1"
TRACK_MANIFEST_SCHEMA_VERSION = "cog4d_track_manifest_v1"


class ObservationStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"
    SUPPRESSED = "suppressed"


class TrackStatus(StrEnum):
    ACTIVE = "active"
    SELECTED = "selected"
    REJECTED = "rejected"
    FAILED = "failed"
    SUPPRESSED = "suppressed"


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


def _canonical_bbox(
    bbox: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    result = tuple(_canonical_float(value, "bbox coordinate") for value in bbox)
    if len(result) != 4:
        raise ContractError("bbox_xyxy must contain four coordinates")
    x0, y0, x1, y1 = result
    if x1 <= x0 or y1 <= y0:
        raise ContractError("bbox_xyxy must be finite with positive area")
    return result


def _readonly_mask(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    result = np.asarray(mask, dtype=np.bool_).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class TrackObservation:
    """In-memory raw and optional ownership-resolved support for one frame."""

    frame_id: str
    frame_index: int
    mask: NDArray[np.bool_]
    score: float
    bbox_xyxy: tuple[float, float, float, float] | None = None
    owned_mask: NDArray[np.bool_] | None = None
    native_object_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        object.__setattr__(self, "score", _canonical_float(self.score, "track score"))
        object.__setattr__(self, "bbox_xyxy", _canonical_bbox(self.bbox_xyxy))
        if not self.frame_id or self.frame_index < 0:
            raise ContractError("invalid track observation identity")
        mask = _readonly_mask(self.mask)
        if mask.ndim != 2:
            raise ContractError("track mask must have shape [H, W]")
        if not np.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ContractError("track score must be finite and in [0, 1]")
        object.__setattr__(self, "mask", mask)
        if self.owned_mask is not None:
            owned = _readonly_mask(self.owned_mask)
            if owned.shape != mask.shape:
                raise ContractError("owned_mask must match raw mask shape")
            if np.any(owned & ~mask):
                raise ContractError("owned_mask must be a subset of the raw mask")
            object.__setattr__(self, "owned_mask", owned)

    @property
    def mask_pixel_count(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass(frozen=True, slots=True)
class ObjectTrack:
    track_id: int
    track_uid: str
    query_id: str
    camera_id: str
    observations: tuple[TrackObservation, ...]
    status: TrackStatus = TrackStatus.ACTIVE
    semantic_label: str | None = None
    track_token: str | None = None
    reason_code: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(self, "observations", tuple(self.observations))
        try:
            object.__setattr__(self, "status", TrackStatus(self.status))
        except ValueError as error:
            raise ContractError(f"unsupported track status: {self.status!r}") from error
        if self.track_id < 0:
            raise ContractError("track_id must be non-negative")
        for name, value in (
            ("track_uid", self.track_uid),
            ("query_id", self.query_id),
            ("camera_id", self.camera_id),
        ):
            if not value:
                raise ContractError(f"{name} must be non-empty")
        validate_path_component(self.track_uid, "track_uid")
        indices = tuple(item.frame_index for item in self.observations)
        if indices != tuple(sorted(indices)) or len(indices) != len(set(indices)):
            raise ContractError("track observations must have unique ascending indices")
        if (
            self.status in {TrackStatus.ACTIVE, TrackStatus.SELECTED}
            and not self.observations
        ):
            raise ContractError("active/selected tracks require observations")
        if (
            self.status
            in {
                TrackStatus.REJECTED,
                TrackStatus.FAILED,
                TrackStatus.SUPPRESSED,
            }
            and not self.reason_code
        ):
            raise ContractError("non-active tracks require a reason_code")


@dataclass(frozen=True, slots=True)
class StagedFrame(JsonContract):
    frame_id: str
    frame_index: int
    staged_name: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        if not self.frame_id or not self.staged_name or self.frame_index < 0:
            raise ContractError("invalid staged-frame mapping")


@dataclass(frozen=True, slots=True)
class TrackSet:
    sequence_id: str
    tracks: tuple[ObjectTrack, ...]
    backend: BackendProvenance
    staged_frames: tuple[StagedFrame, ...] = ()
    schema_version: str = TRACK_SET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", tuple(self.tracks))
        object.__setattr__(self, "staged_frames", tuple(self.staged_frames))
        validate_schema_version(self.schema_version, TRACK_SET_SCHEMA_VERSION)
        if not self.sequence_id:
            raise ContractError("TrackSet sequence_id must be non-empty")
        ids = tuple(track.track_id for track in self.tracks)
        uids = tuple(track.track_uid for track in self.tracks)
        if len(ids) != len(set(ids)) or len(uids) != len(set(uids)):
            raise ContractError("TrackSet track IDs and UIDs must be unique")
        if ids != tuple(range(len(self.tracks))) or uids != tuple(sorted(uids)):
            raise ContractError(
                "TrackSet must assign compact track IDs after sorting stable UIDs"
            )
        staged_indices = tuple(frame.frame_index for frame in self.staged_frames)
        if staged_indices and staged_indices != tuple(range(len(self.staged_frames))):
            raise ContractError("staged frames must preserve contiguous manifest order")


@dataclass(frozen=True, slots=True)
class TrackObservationRecord(JsonContract):
    frame_id: str
    frame_index: int
    status: ObservationStatus
    score: float | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None
    mask_pixel_count: int = 0
    valid_point_count: int = 0
    valid_point_ratio: float = 0.0
    excluded_region_overlap: float = 0.0
    touches_border: bool = False
    raw_mask: ArrayArtifact | None = None
    owned_mask: ArrayArtifact | None = None
    camera_local_partial: PointCloudArtifact | None = None
    world_partial: PointCloudArtifact | None = None
    owned_camera_local_partial: PointCloudArtifact | None = None
    owned_world_partial: PointCloudArtifact | None = None
    reason_code: str | None = None
    matching_support: ArrayArtifact | None = None
    retry_support: ArrayArtifact | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.matching_support is None:
            result.pop("matching_support")
        if self.retry_support is None:
            result.pop("retry_support")
        return result

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        try:
            object.__setattr__(self, "status", ObservationStatus(self.status))
        except ValueError as error:
            raise ContractError(
                f"unsupported observation status: {self.status!r}"
            ) from error
        if self.score is not None:
            object.__setattr__(
                self, "score", _canonical_float(self.score, "observation score")
            )
        object.__setattr__(self, "bbox_xyxy", _canonical_bbox(self.bbox_xyxy))
        object.__setattr__(
            self,
            "mask_pixel_count",
            _canonical_int(self.mask_pixel_count, "mask_pixel_count"),
        )
        object.__setattr__(
            self,
            "valid_point_count",
            _canonical_int(self.valid_point_count, "valid_point_count"),
        )
        object.__setattr__(
            self,
            "valid_point_ratio",
            _canonical_float(self.valid_point_ratio, "valid_point_ratio"),
        )
        object.__setattr__(
            self,
            "excluded_region_overlap",
            _canonical_float(self.excluded_region_overlap, "excluded_region_overlap"),
        )
        if not self.frame_id or self.frame_index < 0:
            raise ContractError("invalid persisted observation identity")
        if self.score is not None and not 0.0 <= self.score <= 1.0:
            raise ContractError("observation score must be in [0, 1]")
        if self.mask_pixel_count < 0 or self.valid_point_count < 0:
            raise ContractError("observation counts must be non-negative")
        if self.retry_support is not None and (
            self.matching_support is not None or self.owned_mask is None
        ):
            raise ContractError("retry support requires an owned first-pass mask")
        support = self.matching_support or self.retry_support
        if support is not None:
            if (
                self.status is not ObservationStatus.ACCEPTED
                or self.raw_mask is None
                or support.shape != self.raw_mask.shape
                or np.dtype(support.dtype) != np.dtype(bool)
            ):
                raise ContractError("matching support requires an accepted mask grid")
        for name, value in (
            ("valid_point_ratio", self.valid_point_ratio),
            ("excluded_region_overlap", self.excluded_region_overlap),
        ):
            if not 0.0 <= value <= 1.0:
                raise ContractError(f"{name} must be in [0, 1]")
        if self.status is not ObservationStatus.ACCEPTED and not self.reason_code:
            raise ContractError("non-accepted observations require a reason_code")


@dataclass(frozen=True, slots=True)
class ObjectTrackRecord(JsonContract):
    track_id: int
    track_uid: str
    query_id: str
    camera_id: str
    status: TrackStatus
    observations: tuple[TrackObservationRecord, ...]
    semantic_label: str | None = None
    track_token: str | None = None
    reason_code: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(self, "observations", tuple(self.observations))
        try:
            object.__setattr__(self, "status", TrackStatus(self.status))
        except ValueError as error:
            raise ContractError(f"unsupported track status: {self.status!r}") from error
        if (
            self.track_id < 0
            or not self.track_uid
            or not self.query_id
            or not self.camera_id
        ):
            raise ContractError("invalid persisted track identity")
        validate_path_component(self.track_uid, "track_uid")
        indices = tuple(item.frame_index for item in self.observations)
        if indices != tuple(sorted(indices)) or len(indices) != len(set(indices)):
            raise ContractError(
                "persisted observations must have unique ascending indices"
            )
        if self.status in {TrackStatus.ACTIVE, TrackStatus.SELECTED} and not indices:
            raise ContractError("active/selected persisted tracks require observations")
        if (
            self.status
            in {
                TrackStatus.REJECTED,
                TrackStatus.FAILED,
                TrackStatus.SUPPRESSED,
            }
            and not self.reason_code
        ):
            raise ContractError("terminal non-selected tracks require a reason_code")


@dataclass(frozen=True, slots=True)
class TrackManifest(JsonContract):
    sequence_id: str
    tracks: tuple[ObjectTrackRecord, ...]
    reference_decisions: tuple[ReferenceDecision, ...]
    backend: BackendProvenance
    input_manifest_sha256: str
    config_hash: str
    staged_frames: tuple[StagedFrame, ...] = ()
    schema_version: str = TRACK_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", tuple(self.tracks))
        object.__setattr__(self, "reference_decisions", tuple(self.reference_decisions))
        object.__setattr__(self, "staged_frames", tuple(self.staged_frames))
        validate_schema_version(self.schema_version, TRACK_MANIFEST_SCHEMA_VERSION)
        validate_sha256(self.input_manifest_sha256, "input_manifest_sha256")
        validate_sha256(self.config_hash, "config_hash")
        if not self.sequence_id:
            raise ContractError("TrackManifest sequence_id must be non-empty")
        if self.backend.config_hash not in {None, self.config_hash}:
            raise ContractError("tracking backend config hash does not match manifest")
        ids = tuple(track.track_id for track in self.tracks)
        uids = tuple(track.track_uid for track in self.tracks)
        if ids != tuple(range(len(ids))) or uids != tuple(sorted(set(uids))):
            raise ContractError(
                "persisted tracks require compact IDs and sorted unique UIDs"
            )
        decision_ids = tuple(item.track_id for item in self.reference_decisions)
        if len(decision_ids) != len(set(decision_ids)):
            raise ContractError("reference decisions must be unique by track_id")
        if set(decision_ids) != set(ids):
            raise ContractError("every persisted track requires one reference decision")
        tracks_by_id = {track.track_id: track for track in self.tracks}
        for decision in self.reference_decisions:
            track = tracks_by_id[decision.track_id]
            if decision.track_uid != track.track_uid:
                raise ContractError("reference decision track_uid does not match track")
            expected_status = {
                TrackStatus.SELECTED: ReferenceStatus.SELECTED,
                TrackStatus.REJECTED: ReferenceStatus.REJECTED,
                TrackStatus.SUPPRESSED: ReferenceStatus.REJECTED,
                TrackStatus.FAILED: ReferenceStatus.FAILED,
            }.get(track.status)
            if decision.status is not expected_status:
                raise ContractError(
                    "track and reference-decision statuses do not match"
                )
        staged_indices = tuple(frame.frame_index for frame in self.staged_frames)
        staged_ids = tuple(frame.frame_id for frame in self.staged_frames)
        staged_names = tuple(frame.staged_name for frame in self.staged_frames)
        if staged_indices and staged_indices != tuple(range(len(staged_indices))):
            raise ContractError("staged frames must preserve contiguous manifest order")
        if len(staged_ids) != len(set(staged_ids)) or len(staged_names) != len(
            set(staged_names)
        ):
            raise ContractError("staged frame IDs and names must be unique")
