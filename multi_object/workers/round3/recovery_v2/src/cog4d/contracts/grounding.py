"""Persistent track-level scale, pose, and candidate-assignment contracts."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from cog4d.contracts.geometry import BackendProvenance, CoordinateMetadata
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.mesh import CanonicalMeshRecord
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    JsonValue,
    validate_schema_version,
    validate_sha256,
)
from cog4d.contracts.transforms import (
    IDENTITY_MATRIX_3,
    Matrix3,
    canonical_rotation_matrix3,
)

GROUNDED_TRACK_SCHEMA_VERSION = "cog4d_grounded_track_v2"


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


def _canonical_translation(
    value: tuple[float, float, float], name: str
) -> tuple[float, float, float]:
    if not isinstance(value, tuple | list):
        raise ContractError(f"{name} must contain three values")
    result = tuple(_canonical_float(item, name) for item in value)
    if len(result) != 3:
        raise ContractError(f"{name} must contain three values")
    return result[0], result[1], result[2]


@dataclass(frozen=True, slots=True)
class RigidTransform(JsonContract):
    """An SE(3) object pose, excluding the track-shared scale."""

    rotation: Matrix3 = IDENTITY_MATRIX_3
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "rotation", canonical_rotation_matrix3(self.rotation, "rotation")
        )
        object.__setattr__(
            self,
            "translation",
            _canonical_translation(self.translation, "translation"),
        )


@dataclass(frozen=True, slots=True)
class SimilarityTransform(JsonContract):
    """A proper Sim(3) transform from canonical object to scene coordinates."""

    scale: float = 1.0
    rotation: Matrix3 = IDENTITY_MATRIX_3
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale", _canonical_float(self.scale, "scale"))
        object.__setattr__(
            self, "rotation", canonical_rotation_matrix3(self.rotation, "rotation")
        )
        object.__setattr__(
            self,
            "translation",
            _canonical_translation(self.translation, "translation"),
        )
        if self.scale <= 0.0:
            raise ContractError("similarity scale must be positive")

    @property
    def pose(self) -> RigidTransform:
        return RigidTransform(rotation=self.rotation, translation=self.translation)


@dataclass(frozen=True, slots=True)
class GroundedObservation(JsonContract):
    """Selected correspondence hypothesis and SE(3) pose at one observation."""

    frame_id: str
    frame_index: int
    timestamp_seconds: float
    selected_candidate_index: int
    pose: RigidTransform
    support_count: int
    inlier_count: int
    residual: float
    confidence: float
    hypothesis_sha256: str
    scale: float | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.scale is None:
            result.pop("scale")
        return result

    def __post_init__(self) -> None:
        if self.scale is not None:
            object.__setattr__(self, "scale", _canonical_float(self.scale, "scale"))
            if self.scale <= 0:
                raise ContractError("observation scale must be positive")
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        object.__setattr__(
            self,
            "timestamp_seconds",
            _canonical_float(self.timestamp_seconds, "timestamp_seconds"),
        )
        object.__setattr__(
            self,
            "selected_candidate_index",
            _canonical_int(self.selected_candidate_index, "selected_candidate_index"),
        )
        object.__setattr__(
            self,
            "support_count",
            _canonical_int(self.support_count, "support_count"),
        )
        object.__setattr__(
            self, "inlier_count", _canonical_int(self.inlier_count, "inlier_count")
        )
        object.__setattr__(
            self, "residual", _canonical_float(self.residual, "residual")
        )
        object.__setattr__(
            self, "confidence", _canonical_float(self.confidence, "confidence")
        )
        if (
            not isinstance(self.frame_id, str)
            or not self.frame_id
            or self.frame_id.strip() != self.frame_id
            or self.frame_index < 0
            or self.timestamp_seconds < 0.0
        ):
            raise ContractError("invalid grounded observation identity")
        if not isinstance(self.pose, RigidTransform):
            raise ContractError("grounded observation pose must be RigidTransform")
        if self.selected_candidate_index < 0:
            raise ContractError("selected_candidate_index must be non-negative")
        if self.support_count <= 0:
            raise ContractError("grounded observation support_count must be positive")
        if not 0 <= self.inlier_count <= self.support_count:
            raise ContractError("inlier_count must lie in [0, support_count]")
        if self.residual < 0.0:
            raise ContractError("grounding residual must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("grounding confidence must be in [0, 1]")
        if not isinstance(self.hypothesis_sha256, str):
            raise ContractError("hypothesis_sha256 must be a string")
        validate_sha256(self.hypothesis_sha256, "hypothesis_sha256")


@dataclass(frozen=True, slots=True)
class PoseTrajectory(JsonContract):
    """Time-ordered object poses and their state-conditioned assignments."""

    observations: tuple[GroundedObservation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.observations, tuple | list):
            raise ContractError("pose trajectory observations must be an array")
        object.__setattr__(self, "observations", tuple(self.observations))
        if not self.observations:
            raise ContractError("pose trajectory requires at least one observation")
        if any(not isinstance(item, GroundedObservation) for item in self.observations):
            raise ContractError(
                "pose trajectory contains a non-GroundedObservation item"
            )
        indices = tuple(item.frame_index for item in self.observations)
        frame_ids = tuple(item.frame_id for item in self.observations)
        if indices != tuple(sorted(indices)) or len(indices) != len(set(indices)):
            raise ContractError(
                "pose trajectory observations require unique ascending frame indices"
            )
        if len(frame_ids) != len(set(frame_ids)):
            raise ContractError("pose trajectory frame IDs must be unique")
        timestamps = tuple(item.timestamp_seconds for item in self.observations)
        if any(
            second <= first
            for first, second in zip(timestamps, timestamps[1:], strict=False)
        ):
            raise ContractError(
                "pose trajectory timestamps must be strictly increasing"
            )

    @property
    def selected_candidate_indices(self) -> tuple[int, ...]:
        return tuple(item.selected_candidate_index for item in self.observations)


@dataclass(frozen=True, slots=True)
class GroundingDiagnostics(JsonContract):
    """Persisted evidence that alternating joint grounding reached a fixed point."""

    converged: bool
    iterations: int
    objective_history: tuple[float, ...]
    termination_reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.converged, bool):
            raise ContractError("grounding converged flag must be boolean")
        object.__setattr__(
            self, "iterations", _canonical_int(self.iterations, "iterations")
        )
        if not isinstance(self.objective_history, tuple | list):
            raise ContractError("objective_history must be an array")
        history = tuple(
            _canonical_float(value, "objective_history")
            for value in self.objective_history
        )
        object.__setattr__(self, "objective_history", history)
        if self.iterations < 1 or len(history) != self.iterations:
            raise ContractError(
                "grounding iterations must match non-empty objective history"
            )
        if any(value < 0.0 for value in history):
            raise ContractError("grounding objectives must be non-negative")
        if any(
            second > first + 1e-12
            for first, second in zip(history, history[1:], strict=False)
        ):
            raise ContractError("grounding objective history must be non-increasing")
        if (
            not isinstance(self.termination_reason, str)
            or not self.termination_reason.strip()
        ):
            raise ContractError("termination_reason must be non-empty")
        if self.converged and self.termination_reason != "converged":
            raise ContractError("converged grounding requires reason='converged'")


@dataclass(frozen=True, slots=True)
class GroundedTrack(JsonContract):
    """One canonical object, one scale, and its supported pose trajectory."""

    sequence_id: str
    track_id: int
    track_uid: str
    canonical_mesh: CanonicalMeshRecord
    scene_coordinate: CoordinateMetadata
    shared_scale: float
    trajectory: PoseTrajectory
    completion_manifest_sha256: str
    completion_config_hash: str
    grounding_config_hash: str
    diagnostics: GroundingDiagnostics
    backend: BackendProvenance
    schema_version: str = GROUNDED_TRACK_SCHEMA_VERSION
    scale_mode: str = "shared"

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.scale_mode == "shared":
            result.pop("scale_mode")
        return result

    def __post_init__(self) -> None:
        if self.scale_mode not in {"shared", "per_observation"}:
            raise ContractError("invalid grounding scale_mode")
        if self.scale_mode == "per_observation" and any(
            item.scale is None for item in self.trajectory.observations
        ):
            raise ContractError("per_observation track requires observation scales")
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(
            self,
            "shared_scale",
            _canonical_float(self.shared_scale, "shared_scale"),
        )
        validate_schema_version(self.schema_version, GROUNDED_TRACK_SCHEMA_VERSION)
        if (
            not isinstance(self.sequence_id, str)
            or not self.sequence_id
            or self.sequence_id.strip() != self.sequence_id
            or self.track_id < 0
            or not isinstance(self.track_uid, str)
            or not self.track_uid
        ):
            raise ContractError("invalid grounded track identity")
        validate_path_component(self.track_uid, "track_uid")
        if not isinstance(self.canonical_mesh, CanonicalMeshRecord):
            raise ContractError("grounded track canonical_mesh has the wrong type")
        if not isinstance(self.scene_coordinate, CoordinateMetadata):
            raise ContractError("grounded track scene_coordinate has the wrong type")
        if not isinstance(self.trajectory, PoseTrajectory):
            raise ContractError("grounded track trajectory has the wrong type")
        if not isinstance(self.backend, BackendProvenance):
            raise ContractError("grounded track backend has the wrong type")
        if not isinstance(self.diagnostics, GroundingDiagnostics):
            raise ContractError("grounded track diagnostics have the wrong type")
        if not self.diagnostics.converged:
            raise ContractError("terminal grounded tracks must be converged")
        if self.shared_scale <= 0.0:
            raise ContractError("grounded track shared_scale must be positive")
        for name in (
            "completion_manifest_sha256",
            "completion_config_hash",
            "grounding_config_hash",
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ContractError(f"{name} must be a string")
            validate_sha256(value, name)
        if self.backend.config_hash not in {None, self.grounding_config_hash}:
            raise ContractError("grounding backend config hash does not match track")
