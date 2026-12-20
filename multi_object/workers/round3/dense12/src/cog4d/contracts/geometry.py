"""Runtime and persisted geometry contracts with explicit coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral, Real
from typing import TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.provenance import SourceCheckoutProvenance
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    validate_schema_version,
    validate_sha256,
)
from cog4d.contracts.transforms import (
    IDENTITY_MATRIX_4,
    canonical_affine_matrix4,
    canonical_rigid_matrix4,
)
from cog4d.contracts.transforms import Matrix4 as Matrix4

GEOMETRY_SCHEMA_VERSION = "cog4d_geometry_v1"
BACKEND_PROVENANCE_SCHEMA_VERSION = "cog4d_backend_provenance_v2"


class Handedness(StrEnum):
    RIGHT = "right"
    LEFT = "left"


@dataclass(frozen=True, slots=True)
class CoordinateMetadata(JsonContract):
    """Complete declaration for interpreting stored 3D values."""

    space: str
    axes: tuple[str, str, str]
    handedness: Handedness
    units: str
    glb_vertices: str
    pose_semantics: str
    conversion_from_source: Matrix4 = IDENTITY_MATRIX_4
    conversion_version: str = "cog4d_coordinates_v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", tuple(self.axes))
        try:
            object.__setattr__(self, "handedness", Handedness(self.handedness))
        except ValueError as error:
            raise ContractError(
                f"unsupported handedness: {self.handedness!r}"
            ) from error
        object.__setattr__(
            self,
            "conversion_from_source",
            canonical_affine_matrix4(
                self.conversion_from_source, "conversion_from_source"
            ),
        )
        for name, value in (
            ("space", self.space),
            ("units", self.units),
            ("glb_vertices", self.glb_vertices),
            ("pose_semantics", self.pose_semantics),
            ("conversion_version", self.conversion_version),
        ):
            if not value.strip():
                raise ContractError(f"coordinate {name} must be non-empty")
        if len(set(self.axes)) != 3 or any(not axis.strip() for axis in self.axes):
            raise ContractError("coordinate axes must contain three unique labels")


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
class BackendProvenance(JsonContract):
    """Exact backend identity using the explicitly versioned V2 wire format.

    The earlier unversioned mapping is intentionally unsupported.  Keeping the
    version at this nested boundary lets every containing manifest reject stale
    provenance without coupling unrelated top-level schema revisions.
    """

    name: str
    source_commit: str | None = None
    source_dirty: bool = False
    source_fingerprint_sha256: str | None = None
    source_fingerprint_algorithm: str | None = None
    checkpoint_id: str | None = None
    checkpoint_sha256: str | None = None
    config_hash: str | None = None
    device: str | None = None
    dtype: str | None = None
    resolved_inference_module_path: str | None = None
    resolved_inference_module_sha256: str | None = None
    worker_executable: str | None = None
    worker_python_version: str | None = None
    declared_python_paths: tuple[str, ...] = ()
    declared_conda_prefix: str | None = None
    actual_python_paths: tuple[str, ...] = ()
    actual_conda_prefix: str | None = None
    auxiliary_sources: tuple[SourceCheckoutProvenance, ...] = ()
    schema_version: str = BACKEND_PROVENANCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_schema_version(
            self.schema_version,
            BACKEND_PROVENANCE_SCHEMA_VERSION,
        )
        if not self.name.strip():
            raise ContractError("backend provenance name must be non-empty")
        if not isinstance(self.source_dirty, bool):
            raise ContractError("backend provenance source_dirty must be boolean")
        if self.source_dirty:
            if self.source_fingerprint_sha256 is None:
                raise ContractError(
                    "dirty source provenance requires source_fingerprint_sha256"
                )
            if not self.source_fingerprint_algorithm:
                raise ContractError(
                    "dirty source provenance requires source_fingerprint_algorithm"
                )
        if (self.source_fingerprint_sha256 is None) != (
            self.source_fingerprint_algorithm is None
        ):
            raise ContractError(
                "source fingerprint digest and algorithm must be declared together"
            )
        if self.source_fingerprint_sha256 is not None:
            validate_sha256(
                self.source_fingerprint_sha256,
                "source_fingerprint_sha256",
            )
        if self.checkpoint_sha256 is not None:
            validate_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        if self.config_hash is not None:
            validate_sha256(self.config_hash, "config_hash")
        if (self.resolved_inference_module_path is None) != (
            self.resolved_inference_module_sha256 is None
        ):
            raise ContractError(
                "resolved inference module path and digest must be declared together"
            )
        if self.resolved_inference_module_sha256 is not None:
            validate_sha256(
                self.resolved_inference_module_sha256,
                "resolved_inference_module_sha256",
            )
        if (self.worker_executable is None) != (self.worker_python_version is None):
            raise ContractError(
                "worker executable and Python version must be declared together"
            )
        for name in (
            "source_commit",
            "source_fingerprint_algorithm",
            "checkpoint_id",
            "device",
            "dtype",
            "resolved_inference_module_path",
            "worker_executable",
            "worker_python_version",
            "declared_conda_prefix",
            "actual_conda_prefix",
        ):
            value = getattr(self, name)
            if value is not None and not value.strip():
                raise ContractError(f"backend provenance {name} must be non-empty")
        for name in ("declared_python_paths", "actual_python_paths"):
            values = getattr(self, name)
            if any(not value.strip() for value in values):
                raise ContractError(
                    f"backend provenance {name} must contain non-empty paths"
                )


@dataclass(frozen=True, slots=True)
class FileArtifact(JsonContract):
    path: str
    sha256: str
    media_type: str
    byte_count: int | None = None

    def __post_init__(self) -> None:
        if self.byte_count is not None:
            object.__setattr__(
                self,
                "byte_count",
                _canonical_int(self.byte_count, "artifact byte_count"),
            )
        if not self.path:
            raise ContractError("artifact path must be non-empty")
        validate_sha256(self.sha256)
        if not self.media_type:
            raise ContractError("artifact media_type must be non-empty")
        if self.byte_count is not None and self.byte_count < 0:
            raise ContractError("artifact byte_count must be non-negative")


@dataclass(frozen=True, slots=True)
class ArrayArtifact(JsonContract):
    path: str
    sha256: str
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "shape",
            tuple(_canonical_int(item, "array shape dimension") for item in self.shape),
        )
        if not self.path:
            raise ContractError("array artifact path must be non-empty")
        validate_sha256(self.sha256)
        if not self.shape or any(dimension < 1 for dimension in self.shape):
            raise ContractError("array artifact shape must contain positive dimensions")
        if not self.dtype:
            raise ContractError("array artifact dtype must be non-empty")


@dataclass(frozen=True, slots=True)
class PointCloudArtifact(JsonContract):
    path: str
    sha256: str
    point_count: int
    dtype: str
    coordinate: CoordinateMetadata
    color_format: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "point_count", _canonical_int(self.point_count, "point_count")
        )
        if not self.path:
            raise ContractError("point-cloud artifact path must be non-empty")
        validate_sha256(self.sha256)
        if self.point_count < 0:
            raise ContractError("point_count must be non-negative")
        if not self.dtype:
            raise ContractError("point-cloud dtype must be non-empty")


_ScalarT = TypeVar("_ScalarT", bound=np.generic)


def _readonly_array(
    value: NDArray[np.generic], *, dtype: type[_ScalarT]
) -> NDArray[_ScalarT]:
    result = np.asarray(value, dtype=dtype).copy()
    result.setflags(write=False)
    return cast(NDArray[_ScalarT], result)


@dataclass(frozen=True, slots=True)
class GeometryFrame:
    """In-memory backend output; arrays are copied and made read-only."""

    frame_id: str
    frame_index: int
    pointmap: NDArray[np.float32]
    confidence: NDArray[np.float32]
    validity: NDArray[np.bool_]
    c2w: NDArray[np.float32]
    world_points: NDArray[np.float32]
    coordinate: CoordinateMetadata
    local_coordinate: CoordinateMetadata
    raw_confidence: NDArray[np.float32] | None = None
    source_resolution: tuple[int, int] | None = None
    processed_resolution: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        if self.source_resolution is not None:
            object.__setattr__(
                self,
                "source_resolution",
                tuple(
                    _canonical_int(item, "source resolution")
                    for item in self.source_resolution
                ),
            )
        if self.processed_resolution is not None:
            object.__setattr__(
                self,
                "processed_resolution",
                tuple(
                    _canonical_int(item, "processed resolution")
                    for item in self.processed_resolution
                ),
            )
        if not self.frame_id:
            raise ContractError("geometry frame_id must be non-empty")
        if self.frame_index < 0:
            raise ContractError("geometry frame_index must be non-negative")
        pointmap = _readonly_array(self.pointmap, dtype=np.float32)
        confidence = _readonly_array(self.confidence, dtype=np.float32)
        validity = _readonly_array(self.validity, dtype=np.bool_)
        c2w = _readonly_array(self.c2w, dtype=np.float32)
        canonical_rigid_matrix4(c2w, "c2w")
        world_points = _readonly_array(self.world_points, dtype=np.float32)
        if pointmap.ndim != 3 or pointmap.shape[-1] != 3:
            raise ContractError("pointmap must have shape [H, W, 3]")
        height, width, _ = pointmap.shape
        if confidence.shape != (height, width):
            raise ContractError("confidence must have shape [H, W]")
        if validity.shape != (height, width):
            raise ContractError("validity must have shape [H, W]")
        if world_points.shape != pointmap.shape:
            raise ContractError("world_points must match pointmap shape")
        if not np.isfinite(confidence).all():
            raise ContractError("confidence must contain only finite values")
        if np.any((confidence < 0.0) | (confidence > 1.0)):
            raise ContractError("confidence must contain probabilities in [0, 1]")
        if self.processed_resolution not in {None, (width, height)}:
            raise ContractError(
                "processed_resolution must equal pointmap (width, height)"
            )
        if self.source_resolution is not None and (
            self.source_resolution[0] < 1 or self.source_resolution[1] < 1
        ):
            raise ContractError("source_resolution must contain positive dimensions")
        object.__setattr__(self, "pointmap", pointmap)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "validity", validity)
        object.__setattr__(self, "c2w", c2w)
        object.__setattr__(self, "world_points", world_points)
        if self.raw_confidence is not None:
            raw = _readonly_array(self.raw_confidence, dtype=np.float32)
            if raw.shape != (height, width):
                raise ContractError("raw_confidence must have shape [H, W]")
            object.__setattr__(self, "raw_confidence", raw)


@dataclass(frozen=True, slots=True)
class GeometrySequence:
    sequence_id: str
    frames: tuple[GeometryFrame, ...]
    backend: BackendProvenance
    schema_version: str = GEOMETRY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", tuple(self.frames))
        validate_schema_version(self.schema_version, GEOMETRY_SCHEMA_VERSION)
        if not self.sequence_id or not self.frames:
            raise ContractError(
                "GeometrySequence requires an ID and at least one frame"
            )
        indices = tuple(frame.frame_index for frame in self.frames)
        if indices != tuple(range(len(self.frames))):
            raise ContractError("geometry frames must be in contiguous manifest order")
        ids = tuple(frame.frame_id for frame in self.frames)
        if len(ids) != len(set(ids)):
            raise ContractError("geometry frame IDs must be unique")


@dataclass(frozen=True, slots=True)
class FrameGeometryArtifact(JsonContract):
    frame_id: str
    frame_index: int
    local_raw: ArrayArtifact
    world_raw: ArrayArtifact
    confidence_probability: ArrayArtifact
    validity_mask: ArrayArtifact
    t_world_from_camera: Matrix4
    coordinate: CoordinateMetadata
    local_coordinate: CoordinateMetadata
    confidence_kind: str
    confidence_threshold: float
    source_resolution: tuple[int, int]
    processed_resolution: tuple[int, int]
    confidence_raw: ArrayArtifact | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        object.__setattr__(
            self,
            "confidence_threshold",
            _canonical_float(self.confidence_threshold, "confidence_threshold"),
        )
        object.__setattr__(
            self,
            "t_world_from_camera",
            canonical_rigid_matrix4(self.t_world_from_camera, "t_world_from_camera"),
        )
        object.__setattr__(
            self,
            "source_resolution",
            tuple(
                _canonical_int(item, "source resolution")
                for item in self.source_resolution
            ),
        )
        object.__setattr__(
            self,
            "processed_resolution",
            tuple(
                _canonical_int(item, "processed resolution")
                for item in self.processed_resolution
            ),
        )
        if self.frame_index < 0 or not self.frame_id:
            raise ContractError("invalid frame geometry identity")
        height, width, channels = self.local_raw.shape
        if channels != 3 or self.world_raw.shape != (height, width, 3):
            raise ContractError("local/world pointmaps must have shape [H, W, 3]")
        for artifact in (self.confidence_probability, self.validity_mask):
            if artifact.shape != (height, width):
                raise ContractError("confidence/validity shape must match pointmaps")
        if self.confidence_raw is not None and self.confidence_raw.shape != (
            height,
            width,
        ):
            raise ContractError("raw confidence shape must match pointmaps")
        if self.processed_resolution != (width, height):
            raise ContractError("processed_resolution must match stored pointmaps")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ContractError("confidence_threshold must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class GeometryManifest(JsonContract):
    sequence_id: str
    frames: tuple[FrameGeometryArtifact, ...]
    backend: BackendProvenance
    input_manifest_sha256: str
    config_hash: str
    schema_version: str = GEOMETRY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", tuple(self.frames))
        validate_schema_version(self.schema_version, GEOMETRY_SCHEMA_VERSION)
        validate_sha256(self.input_manifest_sha256, "input_manifest_sha256")
        validate_sha256(self.config_hash, "config_hash")
        if not self.sequence_id or not self.frames:
            raise ContractError("GeometryManifest requires an ID and frame records")
        if self.backend.config_hash not in {None, self.config_hash}:
            raise ContractError("geometry backend config hash does not match manifest")
        indices = tuple(frame.frame_index for frame in self.frames)
        if indices != tuple(range(len(self.frames))):
            raise ContractError("persisted geometry frames must be in manifest order")
        frame_ids = tuple(frame.frame_id for frame in self.frames)
        if len(frame_ids) != len(set(frame_ids)):
            raise ContractError("persisted geometry frame IDs must be unique")
