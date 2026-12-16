"""Logical completion jobs, runtime meshes, and persisted completion records."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral
from typing import Self

from cog4d.contracts.geometry import (
    BackendProvenance,
    CoordinateMetadata,
)
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.mesh import CanonicalMeshPayload as CanonicalMeshPayload
from cog4d.contracts.mesh import CanonicalMeshRecord as CanonicalMeshRecord
from cog4d.contracts.mesh import CompletionTransform as CompletionTransform
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    JsonValue,
    canonical_json_bytes,
    validate_sha256,
)

COMPLETION_REQUEST_SCHEMA_VERSION = "cog4d_completion_request_v1"
COMPLETION_MANIFEST_SCHEMA_VERSION = "cog4d_completion_manifest_v1"
COMPLETION_REQUEST_SCHEMA_VERSION_V2 = "cog4d_completion_request_v2"
COMPLETION_MANIFEST_SCHEMA_VERSION_V2 = "cog4d_completion_manifest_v2"
SEED_POLICY_VERSION = "explicit_run_seed_v1"


def validate_random_seed(value: object) -> int | None:
    if value is None:
        return None
    seed = _canonical_int(value, "random_seed")
    if seed < 0:
        raise ContractError("random_seed must be non-negative")
    return seed


def validate_seed_schema(
    schema: str, legacy: str, current: str, seed: int | None
) -> None:
    if schema not in {legacy, current}:
        raise ContractError(f"unsupported seed-aware schema: {schema}")
    if (schema == legacy) != (seed is None):
        raise ContractError("legacy schema requires no seed; v2 requires random_seed")


class _OptionalSeedContract(JsonContract):
    def to_dict(self) -> dict[str, JsonValue]:
        result = super().to_dict()
        if result.get("random_seed") is None:
            result.pop("random_seed", None)
        return result


def _canonical_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer")
    return int(value)


class CompletionStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"


class AttemptStatus(StrEnum):
    STARTED = "started"
    SUCCESS = "success"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class CompletionCandidate(JsonContract):
    frame_id: str
    frame_index: int
    rgb_path: str | None = None
    mask_path: str | None = None
    pointmap_path: str | None = None
    rgb_sha256: str | None = None
    mask_sha256: str | None = None
    pointmap_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frame_index",
            _canonical_int(self.frame_index, "candidate frame_index"),
        )
        if not self.frame_id or self.frame_index < 0:
            raise ContractError("invalid completion candidate identity")
        for path_name in ("rgb", "mask", "pointmap"):
            path = getattr(self, f"{path_name}_path")
            digest = getattr(self, f"{path_name}_sha256")
            if (path is None) != (digest is None):
                raise ContractError(
                    f"{path_name}_path and {path_name}_sha256 must be supplied together"
                )
            if path is not None:
                if not isinstance(path, str) or not path.strip():
                    raise ContractError(f"{path_name}_path must be a non-empty string")
            if digest is not None:
                validate_sha256(digest, f"{path_name}_sha256")

    @property
    def has_artifact_inputs(self) -> bool:
        return all(
            isinstance(path := getattr(self, f"{name}_path"), str)
            and bool(path.strip())
            for name in ("rgb", "mask", "pointmap")
        )


def completion_job_key(
    *,
    track_uid: str,
    input_hash: str,
    config_hash: str,
    checkpoint_id: str,
    random_seed: int | None = None,
) -> str:
    """Derive the idempotency key for one logical track/provenance job."""

    digest = hashlib.sha256(
        canonical_json_bytes(
            {
                "track_uid": track_uid,
                "input_hash": input_hash,
                "config_hash": config_hash,
                "checkpoint_id": checkpoint_id,
                **(
                    {"random_seed": validate_random_seed(random_seed)}
                    if random_seed is not None
                    else {}
                ),
            }
        )
    ).hexdigest()
    return f"completion_{digest}"


@dataclass(frozen=True, slots=True)
class CompletionRequest(_OptionalSeedContract):
    sequence_id: str
    track_id: int
    track_uid: str
    logical_job_key: str
    candidates: tuple[CompletionCandidate, ...]
    preferred_reference_frame: str
    input_hash: str
    config_hash: str
    checkpoint_id: str
    requires_artifacts: bool = False
    schema_version: str = COMPLETION_REQUEST_SCHEMA_VERSION
    random_seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(
            self, "track_id", _canonical_int(self.track_id, "completion track_id")
        )
        object.__setattr__(self, "random_seed", validate_random_seed(self.random_seed))
        validate_seed_schema(
            self.schema_version,
            COMPLETION_REQUEST_SCHEMA_VERSION,
            COMPLETION_REQUEST_SCHEMA_VERSION_V2,
            self.random_seed,
        )
        if not self.sequence_id or self.track_id < 0 or not self.track_uid:
            raise ContractError("invalid completion request identity")
        validate_path_component(self.track_uid, "track_uid")
        if not self.logical_job_key or not self.checkpoint_id:
            raise ContractError(
                "completion job key and checkpoint_id must be non-empty"
            )
        validate_sha256(self.input_hash, "input_hash")
        validate_sha256(self.config_hash, "config_hash")
        object.__setattr__(
            self,
            "logical_job_key",
            completion_job_key(
                track_uid=self.track_uid,
                input_hash=self.input_hash,
                config_hash=self.config_hash,
                checkpoint_id=self.checkpoint_id,
                random_seed=self.random_seed,
            ),
        )
        if not self.candidates:
            raise ContractError("completion request requires at least one candidate")
        frame_ids = tuple(candidate.frame_id for candidate in self.candidates)
        if len(frame_ids) != len(set(frame_ids)):
            raise ContractError("completion candidates must have unique frame IDs")
        if frame_ids[0] != self.preferred_reference_frame:
            raise ContractError("preferred reference must be the first candidate")
        if self.requires_artifacts:
            self.validate_artifact_inputs()

    def validate_artifact_inputs(self) -> None:
        """Require path/hash triples before dispatching a real worker job."""

        missing = [
            candidate.frame_id
            for candidate in self.candidates
            if not candidate.has_artifact_inputs
        ]
        if missing:
            raise ContractError(
                "completion candidates lack RGB/mask/pointmap artifacts: "
                + ", ".join(missing)
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        supplied_key = data.get("logical_job_key")
        result = super(CompletionRequest, cls).from_dict(data)
        if supplied_key != result.logical_job_key:
            raise ContractError("logical_job_key does not match request provenance")
        return result


@dataclass(frozen=True, slots=True)
class CanonicalObjectPayload:
    """Runtime completion result; successful payloads carry one canonical mesh."""

    track_id: int
    track_uid: str
    status: CompletionStatus
    mesh: CanonicalMeshPayload | None
    actual_reference_frame: str | None
    coordinate: CoordinateMetadata
    transform: CompletionTransform | None = None
    diagnostic_message: str | None = None
    backend: BackendProvenance | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "track_id", _canonical_int(self.track_id, "canonical track_id")
        )
        try:
            object.__setattr__(self, "status", CompletionStatus(self.status))
        except ValueError as error:
            raise ContractError(
                f"unsupported completion status: {self.status!r}"
            ) from error
        if self.track_id < 0 or not self.track_uid:
            raise ContractError("invalid canonical-object track identity")
        validate_path_component(self.track_uid, "track_uid")
        if self.status is CompletionStatus.SUCCESS:
            if self.mesh is None or not self.actual_reference_frame:
                raise ContractError("successful completion requires mesh and reference")
        elif not self.diagnostic_message:
            raise ContractError("failed completion requires diagnostic_message")


CanonicalObject = CanonicalObjectPayload


@dataclass(frozen=True, slots=True)
class CompletionAttempt(JsonContract):
    logical_job_key: str
    attempt_id: str
    status: AttemptStatus
    started_at: str
    finished_at: str | None = None
    diagnostic_message: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "status", AttemptStatus(self.status))
        except ValueError as error:
            raise ContractError(
                f"unsupported attempt status: {self.status!r}"
            ) from error
        if not self.logical_job_key or not self.attempt_id or not self.started_at:
            raise ContractError(
                "completion attempt identity/timestamp must be non-empty"
            )
        if self.status is not AttemptStatus.STARTED and not self.finished_at:
            raise ContractError("terminal completion attempts require finished_at")
        if self.status is AttemptStatus.FAILED and not self.diagnostic_message:
            raise ContractError("failed attempts require diagnostic_message")


@dataclass(frozen=True, slots=True)
class CanonicalObjectRecord(_OptionalSeedContract):
    track_id: int
    track_uid: str
    logical_job_key: str
    status: CompletionStatus
    actual_reference_frame: str | None
    input_hash: str
    config_hash: str
    checkpoint_id: str
    mesh: CanonicalMeshRecord | None = None
    transform: CompletionTransform | None = None
    diagnostic_message: str | None = None
    random_seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "track_id", _canonical_int(self.track_id, "canonical track_id")
        )
        try:
            object.__setattr__(self, "status", CompletionStatus(self.status))
        except ValueError as error:
            raise ContractError(
                f"unsupported completion status: {self.status!r}"
            ) from error
        if self.track_id < 0 or not self.track_uid or not self.logical_job_key:
            raise ContractError("invalid canonical-object record identity")
        validate_path_component(self.track_uid, "track_uid")
        validate_sha256(self.input_hash, "input_hash")
        validate_sha256(self.config_hash, "config_hash")
        if not self.checkpoint_id:
            raise ContractError("checkpoint_id must be non-empty")
        object.__setattr__(self, "random_seed", validate_random_seed(self.random_seed))
        expected_key = completion_job_key(
            track_uid=self.track_uid,
            input_hash=self.input_hash,
            config_hash=self.config_hash,
            checkpoint_id=self.checkpoint_id,
            random_seed=self.random_seed,
        )
        if self.logical_job_key != expected_key:
            raise ContractError("logical_job_key does not match object provenance")
        if self.status is CompletionStatus.SUCCESS:
            if self.mesh is None or not self.actual_reference_frame:
                raise ContractError(
                    "successful object record requires mesh and reference"
                )
        elif not self.diagnostic_message:
            raise ContractError("failed object record requires diagnostic_message")


@dataclass(frozen=True, slots=True)
class CompletionManifest(JsonContract):
    sequence_id: str
    selected_track_ids: tuple[int, ...]
    objects: tuple[CanonicalObjectRecord, ...]
    attempts: tuple[CompletionAttempt, ...]
    backend: BackendProvenance
    input_manifest_sha256: str
    config_hash: str
    schema_version: str = COMPLETION_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "selected_track_ids",
            tuple(
                _canonical_int(item, "selected track_id")
                for item in self.selected_track_ids
            ),
        )
        object.__setattr__(self, "objects", tuple(self.objects))
        object.__setattr__(self, "attempts", tuple(self.attempts))
        if self.schema_version not in {
            COMPLETION_MANIFEST_SCHEMA_VERSION,
            COMPLETION_MANIFEST_SCHEMA_VERSION_V2,
        }:
            raise ContractError("unsupported completion manifest schema")
        for item in self.objects:
            validate_seed_schema(
                self.schema_version,
                COMPLETION_MANIFEST_SCHEMA_VERSION,
                COMPLETION_MANIFEST_SCHEMA_VERSION_V2,
                item.random_seed,
            )
        validate_sha256(self.input_manifest_sha256, "input_manifest_sha256")
        validate_sha256(self.config_hash, "config_hash")
        if not self.sequence_id:
            raise ContractError("CompletionManifest sequence_id must be non-empty")
        if self.backend.config_hash not in {None, self.config_hash}:
            raise ContractError(
                "completion backend config hash does not match manifest"
            )
        if len(self.selected_track_ids) != len(set(self.selected_track_ids)):
            raise ContractError("selected_track_ids must be unique")
        object_ids = tuple(item.track_id for item in self.objects)
        if len(object_ids) != len(set(object_ids)):
            raise ContractError("completion objects must be unique by track_id")
        logical_keys = tuple(item.logical_job_key for item in self.objects)
        if len(logical_keys) != len(set(logical_keys)):
            raise ContractError(
                "completion objects must have unique logical_job_key values"
            )
        object_uids = tuple(item.track_uid for item in self.objects)
        if len(object_uids) != len(set(object_uids)):
            raise ContractError("completion objects must have unique track_uid values")
        if set(object_ids) != set(self.selected_track_ids):
            raise ContractError(
                "every selected track must have exactly one "
                "success/failure object record"
            )
        keys = {item.logical_job_key for item in self.objects}
        if any(attempt.logical_job_key not in keys for attempt in self.attempts):
            raise ContractError("completion attempt references an unknown logical job")
        if any(item.config_hash != self.config_hash for item in self.objects):
            raise ContractError("completion object config hash does not match manifest")
        if self.backend.checkpoint_id is not None and any(
            item.checkpoint_id != self.backend.checkpoint_id for item in self.objects
        ):
            raise ContractError("completion object checkpoint does not match backend")
        attempt_ids = tuple(item.attempt_id for item in self.attempts)
        if len(attempt_ids) != len(set(attempt_ids)):
            raise ContractError("completion attempt_id values must be unique")
        for item in self.objects:
            history = tuple(
                attempt
                for attempt in self.attempts
                if attempt.logical_job_key == item.logical_job_key
            )
            expected = (
                AttemptStatus.SUCCESS
                if item.status is CompletionStatus.SUCCESS
                else AttemptStatus.FAILED
            )
            if not history or history[-1].status is not expected:
                raise ContractError("terminal attempt status does not match object")
