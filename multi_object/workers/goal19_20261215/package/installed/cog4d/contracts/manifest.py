"""Persisted decomposition and terminal run-manifest contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral

from cog4d.contracts.geometry import ArrayArtifact, FileArtifact, PointCloudArtifact
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    validate_schema_version,
    validate_sha256,
)

SCENE_DECOMPOSITION_SCHEMA_VERSION = "cog4d_scene_decomposition_v1"
RUN_MANIFEST_SCHEMA_VERSION = "cog4d_run_manifest_v1"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class ReasonCode(StrEnum):
    MISSING_MASK = "missing_mask"
    EMPTY_MASK = "empty_mask"
    MISSING_POINTMAP = "missing_pointmap"
    SHAPE_MISMATCH = "shape_mismatch"
    INSUFFICIENT_TRACK_LENGTH = "insufficient_track_length"
    INSUFFICIENT_CONSECUTIVE_VISIBILITY = "insufficient_consecutive_visibility"
    INSUFFICIENT_VALID_SUPPORT = "insufficient_valid_support"
    EXCESSIVE_EXCLUDED_OVERLAP = "excessive_excluded_overlap"
    BORDER_TRUNCATED = "border_truncated"
    NO_USABLE_REFERENCE = "no_usable_reference"
    BACKEND_IMPORT_FAILED = "backend_import_failed"
    COMPLETION_INFERENCE_FAILED = "completion_inference_failed"
    INVALID_MESH = "invalid_mesh"
    ARTIFACT_PROVENANCE_MISMATCH = "artifact_provenance_mismatch"


def _canonical_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer")
    return int(value)


@dataclass(frozen=True, slots=True)
class FramePartition(JsonContract):
    """Disjoint per-frame scene partition plus its source support masks."""

    frame_id: str
    frame_index: int
    pixel_count: int
    owned_foreground_count: int
    unowned_environment_count: int
    excluded_or_unknown_count: int
    invalid_count: int
    raw_foreground_union: ArrayArtifact
    background_exclusion: ArrayArtifact
    unowned_environment: ArrayArtifact
    excluded_or_unknown: ArrayArtifact
    invalid: ArrayArtifact
    owned_foreground: ArrayArtifact | None = None

    def __post_init__(self) -> None:
        for name in (
            "frame_index",
            "pixel_count",
            "owned_foreground_count",
            "unowned_environment_count",
            "excluded_or_unknown_count",
            "invalid_count",
        ):
            object.__setattr__(self, name, _canonical_int(getattr(self, name), name))
        if not self.frame_id or self.frame_index < 0 or self.pixel_count < 1:
            raise ContractError("invalid frame-partition identity or pixel count")
        counts = (
            self.owned_foreground_count,
            self.unowned_environment_count,
            self.excluded_or_unknown_count,
            self.invalid_count,
        )
        if any(count < 0 for count in counts):
            raise ContractError("frame-partition counts must be non-negative")
        if sum(counts) != self.pixel_count:
            raise ContractError(
                "partition invariant failed: owned + unowned + excluded/unknown + "
                "invalid must equal pixel_count"
            )
        shapes = {
            self.raw_foreground_union.shape,
            self.background_exclusion.shape,
            self.unowned_environment.shape,
            self.excluded_or_unknown.shape,
            self.invalid.shape,
        }
        if self.owned_foreground is not None:
            shapes.add(self.owned_foreground.shape)
        if len(shapes) != 1:
            raise ContractError("all frame-partition masks must have one shape")
        shape = next(iter(shapes))
        if len(shape) != 2 or shape[0] * shape[1] != self.pixel_count:
            raise ContractError("partition mask shape must agree with pixel_count")


@dataclass(frozen=True, slots=True)
class TrackArtifact(JsonContract):
    track_id: int
    track_uid: str
    raw_camera_local_partials: tuple[PointCloudArtifact, ...]
    raw_world_partials: tuple[PointCloudArtifact, ...]
    owned_camera_local_partials: tuple[PointCloudArtifact, ...] = ()
    owned_world_partials: tuple[PointCloudArtifact, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        for name in (
            "raw_camera_local_partials",
            "raw_world_partials",
            "owned_camera_local_partials",
            "owned_world_partials",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.track_id < 0 or not self.track_uid:
            raise ContractError("invalid track-artifact identity")
        validate_path_component(self.track_uid, "track_uid")
        if len(self.raw_camera_local_partials) != len(self.raw_world_partials):
            raise ContractError("raw camera/world partial lists must have equal length")
        if len(self.owned_camera_local_partials) != len(self.owned_world_partials):
            raise ContractError(
                "owned camera/world partial lists must have equal length"
            )


@dataclass(frozen=True, slots=True)
class SceneDecompositionManifest(JsonContract):
    sequence_id: str
    geometry_manifest: FileArtifact
    track_manifest: FileArtifact
    frames: tuple[FramePartition, ...]
    tracks: tuple[TrackArtifact, ...]
    unowned_observed_environment: PointCloudArtifact
    input_manifest_sha256: str
    config_hash: str
    schema_version: str = SCENE_DECOMPOSITION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", tuple(self.frames))
        object.__setattr__(self, "tracks", tuple(self.tracks))
        validate_schema_version(self.schema_version, SCENE_DECOMPOSITION_SCHEMA_VERSION)
        if not self.sequence_id or not self.frames:
            raise ContractError("scene decomposition requires an ID and frame records")
        validate_sha256(self.input_manifest_sha256, "input_manifest_sha256")
        validate_sha256(self.config_hash, "config_hash")
        frame_indices = tuple(frame.frame_index for frame in self.frames)
        if frame_indices != tuple(range(len(self.frames))):
            raise ContractError("frame partitions must preserve manifest order")
        frame_ids = tuple(frame.frame_id for frame in self.frames)
        if len(frame_ids) != len(set(frame_ids)):
            raise ContractError("frame partition IDs must be unique")
        track_ids = tuple(track.track_id for track in self.tracks)
        track_uids = tuple(track.track_uid for track in self.tracks)
        if track_ids != tuple(range(len(track_ids))):
            raise ContractError("scene track artifacts require compact track IDs")
        if track_uids != tuple(sorted(set(track_uids))):
            raise ContractError(
                "scene track artifacts require sorted unique track UIDs"
            )


@dataclass(frozen=True, slots=True)
class RunCounts(JsonContract):
    frames: int
    tracks: int
    selected: int
    completion_successes: int
    completion_failures: int

    def __post_init__(self) -> None:
        for name in (
            "frames",
            "tracks",
            "selected",
            "completion_successes",
            "completion_failures",
        ):
            object.__setattr__(self, name, _canonical_int(getattr(self, name), name))
        values = (
            self.frames,
            self.tracks,
            self.selected,
            self.completion_successes,
            self.completion_failures,
        )
        if any(value < 0 for value in values):
            raise ContractError("run counts must be non-negative")
        if self.selected > self.tracks:
            raise ContractError("selected tracks cannot exceed total tracks")
        if self.completion_successes + self.completion_failures != self.selected:
            raise ContractError(
                "completion successes plus failures must equal selected tracks"
            )


@dataclass(frozen=True, slots=True)
class VerifierResult(JsonContract):
    success: bool
    checked_artifacts: int
    errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "errors", tuple(self.errors))
        object.__setattr__(
            self,
            "checked_artifacts",
            _canonical_int(self.checked_artifacts, "checked_artifacts"),
        )
        if self.checked_artifacts < 0:
            raise ContractError("checked_artifacts must be non-negative")
        if self.success and self.errors:
            raise ContractError("a successful verifier result cannot contain errors")
        if not self.success and not self.errors:
            raise ContractError("a failed verifier result must contain errors")


@dataclass(frozen=True, slots=True)
class RunManifest(JsonContract):
    sequence_id: str
    status: RunStatus
    counts: RunCounts
    sequence_manifest: FileArtifact
    object_queries_manifest: FileArtifact
    decomposition_manifest: FileArtifact | None
    completion_manifest: FileArtifact | None
    verifier: VerifierResult | None
    input_manifest_sha256: str
    object_queries_sha256: str
    config_hash: str
    schema_version: str = RUN_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "status", RunStatus(self.status))
        except ValueError as error:
            raise ContractError(f"unsupported run status: {self.status!r}") from error
        validate_schema_version(self.schema_version, RUN_MANIFEST_SCHEMA_VERSION)
        if not self.sequence_id:
            raise ContractError("run sequence_id must be non-empty")
        validate_sha256(self.input_manifest_sha256, "input_manifest_sha256")
        validate_sha256(self.object_queries_sha256, "object_queries_sha256")
        validate_sha256(self.config_hash, "config_hash")
        if self.status is RunStatus.SUCCESS:
            if self.decomposition_manifest is None or self.completion_manifest is None:
                raise ContractError("successful runs require both stage manifests")
            if self.verifier is None or not self.verifier.success:
                raise ContractError(
                    "successful runs require a successful verifier result"
                )
        if self.status is RunStatus.FAILED and self.verifier is not None:
            if self.verifier.success:
                raise ContractError(
                    "failed runs cannot carry a successful verifier result"
                )
