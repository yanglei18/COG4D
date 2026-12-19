"""Scale-free pose cues used to initialize per-observation object grounding."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral, Real

import numpy as np

from cog4d.contracts.completion import (
    _OptionalSeedContract,
    validate_random_seed,
    validate_seed_schema,
)
from cog4d.contracts.geometry import BackendProvenance, FileArtifact
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    validate_schema_version,
    validate_sha256,
)
from cog4d.contracts.transforms import Matrix3, canonical_rotation_matrix3

POSE_INITIALIZATION_MANIFEST_SCHEMA_VERSION = "cog4d_pose_initialization_v1"
POSE_INITIALIZATION_REQUEST_SCHEMA_VERSION = "cog4d_pose_initialization_request_v1"
POSE_INITIALIZATION_REQUEST_SCHEMA_VERSION_V2 = "cog4d_pose_initialization_request_v2"
Vector3 = tuple[float, float, float]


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


def _canonical_vector3(value: object, name: str) -> Vector3:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{name} must be a numeric vector") from error
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ContractError(f"{name} must be a finite 3-vector")
    return tuple(float(item) for item in vector)  # type: ignore[return-value]


class PoseCueStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"


class PoseCueSource(StrEnum):
    COMPLETION_REFERENCE = "completion_reference"
    SAM3D_STAGE1 = "sam3d_stage1"


@dataclass(frozen=True, slots=True)
class PoseInitializationCandidate(JsonContract):
    """Authenticated RGB, mask, and pointmap inputs for one observation."""

    frame_id: str
    frame_index: int
    timestamp_seconds: float
    rgb_path: str
    mask_path: str
    pointmap_path: str
    rgb_sha256: str
    mask_sha256: str
    pointmap_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frame_index",
            _canonical_int(self.frame_index, "frame_index"),
        )
        object.__setattr__(
            self,
            "timestamp_seconds",
            _canonical_float(self.timestamp_seconds, "timestamp_seconds"),
        )
        if (
            not self.frame_id
            or self.frame_id.strip() != self.frame_id
            or self.frame_index < 0
            or self.timestamp_seconds < 0.0
        ):
            raise ContractError("invalid pose candidate identity or timestamp")
        for name in ("rgb_path", "mask_path", "pointmap_path"):
            value = getattr(self, name)
            if not value or value.strip() != value:
                raise ContractError(f"{name} must be a non-empty trimmed path")
        for name in ("rgb_sha256", "mask_sha256", "pointmap_sha256"):
            validate_sha256(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class PoseInitializationRequest(_OptionalSeedContract):
    """One deterministic, ordered SAM3D Stage-1 request for a track."""

    sequence_id: str
    track_id: int
    track_uid: str
    candidates: tuple[PoseInitializationCandidate, ...]
    canonical_conversion_version: str
    input_hash: str
    config_hash: str
    checkpoint_id: str
    stage1_inference_steps: int = 12
    schema_version: str = POSE_INITIALIZATION_REQUEST_SCHEMA_VERSION
    random_seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(
            self,
            "stage1_inference_steps",
            _canonical_int(self.stage1_inference_steps, "stage1_inference_steps"),
        )
        object.__setattr__(self, "random_seed", validate_random_seed(self.random_seed))
        validate_seed_schema(
            self.schema_version,
            POSE_INITIALIZATION_REQUEST_SCHEMA_VERSION,
            POSE_INITIALIZATION_REQUEST_SCHEMA_VERSION_V2,
            self.random_seed,
        )
        if (
            not self.sequence_id
            or self.track_id < 0
            or not self.track_uid
            or not self.canonical_conversion_version.strip()
            or not self.checkpoint_id.strip()
        ):
            raise ContractError("invalid pose initialization request")
        if self.stage1_inference_steps < 1:
            raise ContractError("stage1_inference_steps must be positive")
        validate_path_component(self.track_uid, "track_uid")
        validate_sha256(self.input_hash, "input_hash")
        validate_sha256(self.config_hash, "config_hash")
        if not self.candidates:
            raise ContractError("pose initialization request requires candidates")
        keys = tuple((item.frame_index, item.frame_id) for item in self.candidates)
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ContractError(
                "pose candidates require unique ascending frame identities"
            )


@dataclass(frozen=True, slots=True)
class PoseInitializationOutcome:
    """Runtime camera-space Stage-1 result; deliberately excludes scale."""

    frame_id: str
    frame_index: int
    timestamp_seconds: float
    status: PoseCueStatus
    rotation_camera: Matrix3 | None
    translation_camera: Vector3 | None
    diagnostic_message: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frame_index",
            _canonical_int(self.frame_index, "frame_index"),
        )
        object.__setattr__(
            self,
            "timestamp_seconds",
            _canonical_float(self.timestamp_seconds, "timestamp_seconds"),
        )
        try:
            object.__setattr__(self, "status", PoseCueStatus(self.status))
        except ValueError as error:
            raise ContractError(
                f"unsupported pose outcome status: {self.status}"
            ) from error
        if not self.frame_id or self.frame_index < 0 or self.timestamp_seconds < 0.0:
            raise ContractError("invalid pose outcome identity or timestamp")
        if self.status is PoseCueStatus.SUCCESS:
            if self.rotation_camera is None or self.translation_camera is None:
                raise ContractError("successful pose outcome requires camera pose")
            object.__setattr__(
                self,
                "rotation_camera",
                canonical_rotation_matrix3(self.rotation_camera, "rotation_camera"),
            )
            object.__setattr__(
                self,
                "translation_camera",
                _canonical_vector3(self.translation_camera, "translation_camera"),
            )
        else:
            if self.rotation_camera is not None or self.translation_camera is not None:
                raise ContractError("failed pose outcome cannot contain pose values")
            if not self.diagnostic_message or not self.diagnostic_message.strip():
                raise ContractError("failed pose outcome requires diagnostic_message")


@dataclass(frozen=True, slots=True)
class PoseInitializationPayload:
    """Runtime ordered Stage-1 outcomes returned by the pose backend."""

    track_id: int
    track_uid: str
    outcomes: tuple[PoseInitializationOutcome, ...]
    backend: BackendProvenance

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(self, "outcomes", tuple(self.outcomes))
        if self.track_id < 0 or not self.track_uid or not self.outcomes:
            raise ContractError("invalid pose initialization payload")
        validate_path_component(self.track_uid, "track_uid")
        keys = tuple((item.frame_index, item.frame_id) for item in self.outcomes)
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ContractError(
                "pose outcomes require unique ascending frame identities"
            )


@dataclass(frozen=True, slots=True)
class Sam3DPoseCue(JsonContract):
    """One scale-free pose proposal tied to an exact track observation."""

    sequence_id: str
    track_id: int
    track_uid: str
    frame_id: str
    frame_index: int
    timestamp_seconds: float
    source: PoseCueSource
    status: PoseCueStatus
    rotation_camera: Matrix3 | None
    translation_camera: Vector3 | None
    rotation_scene: Matrix3 | None
    translation_scene: Vector3 | None
    canonical_conversion_version: str
    input_sha256: str
    backend_provenance_sha256: str
    diagnostic_message: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(
            self,
            "frame_index",
            _canonical_int(self.frame_index, "frame_index"),
        )
        object.__setattr__(
            self,
            "timestamp_seconds",
            _canonical_float(self.timestamp_seconds, "timestamp_seconds"),
        )
        try:
            object.__setattr__(self, "source", PoseCueSource(self.source))
            object.__setattr__(self, "status", PoseCueStatus(self.status))
        except ValueError as error:
            raise ContractError("unsupported pose cue source or status") from error
        if (
            not self.sequence_id
            or self.sequence_id.strip() != self.sequence_id
            or self.track_id < 0
            or not self.track_uid
            or not self.frame_id
            or self.frame_index < 0
            or self.timestamp_seconds < 0.0
        ):
            raise ContractError("invalid pose cue identity or timestamp")
        validate_path_component(self.track_uid, "track_uid")
        validate_sha256(self.input_sha256, "input_sha256")
        validate_sha256(
            self.backend_provenance_sha256,
            "backend_provenance_sha256",
        )
        if not self.canonical_conversion_version.strip():
            raise ContractError("canonical_conversion_version must be non-empty")

        pose_fields = (
            self.rotation_camera,
            self.translation_camera,
            self.rotation_scene,
            self.translation_scene,
        )
        if self.status is PoseCueStatus.SUCCESS:
            if any(value is None for value in pose_fields):
                raise ContractError(
                    "successful pose cue requires camera and scene poses"
                )
            object.__setattr__(
                self,
                "rotation_camera",
                canonical_rotation_matrix3(self.rotation_camera, "rotation_camera"),
            )
            object.__setattr__(
                self,
                "translation_camera",
                _canonical_vector3(self.translation_camera, "translation_camera"),
            )
            object.__setattr__(
                self,
                "rotation_scene",
                canonical_rotation_matrix3(self.rotation_scene, "rotation_scene"),
            )
            object.__setattr__(
                self,
                "translation_scene",
                _canonical_vector3(self.translation_scene, "translation_scene"),
            )
        else:
            if any(value is not None for value in pose_fields):
                raise ContractError("failed pose cue cannot contain pose values")
            if not self.diagnostic_message or not self.diagnostic_message.strip():
                raise ContractError("failed pose cue requires diagnostic_message")


@dataclass(frozen=True, slots=True)
class TrackPoseCueRecord(JsonContract):
    """Ordered pose-initialization outcomes for one persistent object track."""

    track_id: int
    track_uid: str
    canonical_frame_id: str
    observations: tuple[Sam3DPoseCue, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(self, "observations", tuple(self.observations))
        if self.track_id < 0 or not self.track_uid or not self.canonical_frame_id:
            raise ContractError("invalid track pose-cue identity")
        validate_path_component(self.track_uid, "track_uid")
        if not self.observations:
            raise ContractError("track pose-cue record requires observations")
        if any(
            item.track_id != self.track_id or item.track_uid != self.track_uid
            for item in self.observations
        ):
            raise ContractError("pose cue references a different track")
        keys = tuple((item.frame_index, item.frame_id) for item in self.observations)
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ContractError("pose cues require unique ascending frame identities")
        canonical = tuple(
            item
            for item in self.observations
            if item.frame_id == self.canonical_frame_id
        )
        if len(canonical) != 1:
            raise ContractError("canonical frame must appear exactly once")
        if (
            canonical[0].status is not PoseCueStatus.SUCCESS
            or canonical[0].source is not PoseCueSource.COMPLETION_REFERENCE
        ):
            raise ContractError("canonical frame requires a successful completion cue")


@dataclass(frozen=True, slots=True)
class PoseInitializationManifest(JsonContract):
    """Versioned, scale-free pose initialization artifact graph."""

    sequence_id: str
    tracks: tuple[TrackPoseCueRecord, ...]
    cue_artifacts: tuple[FileArtifact, ...]
    backend: BackendProvenance
    completion_manifest_sha256: str
    decomposition_manifest_sha256: str
    config_hash: str
    schema_version: str = POSE_INITIALIZATION_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", tuple(self.tracks))
        object.__setattr__(self, "cue_artifacts", tuple(self.cue_artifacts))
        validate_schema_version(
            self.schema_version,
            POSE_INITIALIZATION_MANIFEST_SCHEMA_VERSION,
        )
        if not self.sequence_id or self.sequence_id.strip() != self.sequence_id:
            raise ContractError("pose manifest sequence_id must be non-empty")
        for name in (
            "completion_manifest_sha256",
            "decomposition_manifest_sha256",
            "config_hash",
        ):
            validate_sha256(getattr(self, name), name)
        if self.backend.config_hash not in {None, self.config_hash}:
            raise ContractError("pose backend config hash does not match manifest")
        track_ids = tuple(item.track_id for item in self.tracks)
        track_uids = tuple(item.track_uid for item in self.tracks)
        if len(track_ids) != len(set(track_ids)) or len(track_uids) != len(
            set(track_uids)
        ):
            raise ContractError("pose manifest tracks must have unique identities")
        if any(
            cue.sequence_id != self.sequence_id
            for track in self.tracks
            for cue in track.observations
        ):
            raise ContractError("pose cue references a different sequence")
        cue_count = sum(len(track.observations) for track in self.tracks)
        if len(self.cue_artifacts) != cue_count:
            raise ContractError("pose manifest must reference every persisted cue")
        paths = tuple(item.path for item in self.cue_artifacts)
        if len(paths) != len(set(paths)):
            raise ContractError("pose cue artifact paths must be unique")
        if any(item.media_type != "application/json" for item in self.cue_artifacts):
            raise ContractError("pose cue artifacts must be JSON")
