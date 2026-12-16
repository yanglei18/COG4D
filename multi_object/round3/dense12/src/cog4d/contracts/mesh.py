"""Canonical mesh runtime payloads and persisted metadata records."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.geometry import CoordinateMetadata, FileArtifact
from cog4d.contracts.serialization import ContractError, JsonContract
from cog4d.contracts.transforms import (
    IDENTITY_MATRIX_3,
    Matrix3,
    canonical_rotation_matrix3,
)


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
class CompletionTransform(JsonContract):
    """SAM3D-predicted metadata, explicitly not a scene-grounding transform."""

    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rotation: Matrix3 = IDENTITY_MATRIX_3
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        scale = tuple(_canonical_float(item, "completion scale") for item in self.scale)
        translation = tuple(
            _canonical_float(item, "completion translation")
            for item in self.translation
        )
        if len(scale) != 3 or len(translation) != 3:
            raise ContractError(
                "completion scale/translation must contain three values"
            )
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "translation", translation)
        object.__setattr__(
            self,
            "rotation",
            canonical_rotation_matrix3(self.rotation, "completion rotation"),
        )
        if any(value <= 0 for value in self.scale):
            raise ContractError("completion scale must be positive")


_ScalarT = TypeVar("_ScalarT", bound=np.generic)


def _readonly_array(
    value: NDArray[np.generic], *, dtype: type[_ScalarT]
) -> NDArray[_ScalarT]:
    result = np.asarray(value, dtype=dtype).copy()
    result.setflags(write=False)
    return cast(NDArray[_ScalarT], result)


@dataclass(frozen=True, slots=True)
class CanonicalMeshPayload:
    """In-memory canonical mesh returned by a completion backend."""

    vertices: NDArray[np.float32]
    faces: NDArray[np.int64]
    colors: NDArray[np.uint8] | None = None

    def __post_init__(self) -> None:
        vertices = _readonly_array(self.vertices, dtype=np.float32)
        raw_faces = np.asarray(self.faces)
        if not np.issubdtype(raw_faces.dtype, np.integer):
            raise ContractError("mesh faces must use an integer dtype")
        faces = _readonly_array(raw_faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
            raise ContractError("mesh vertices must have shape [N, 3] with N >= 3")
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 1:
            raise ContractError("mesh faces must have shape [M, 3] with M >= 1")
        if not np.isfinite(vertices).all():
            raise ContractError("mesh vertices must be finite")
        if np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ContractError("mesh faces contain out-of-range vertex indices")
        if float(np.linalg.norm(np.ptp(vertices, axis=0))) <= 0.0:
            raise ContractError("mesh bounding box must have non-zero diagonal")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)
        if self.colors is not None:
            raw_colors = np.asarray(self.colors)
            if not np.issubdtype(raw_colors.dtype, np.number):
                raise ContractError("mesh colors must use a numeric dtype")
            if not np.isfinite(raw_colors).all():
                raise ContractError("mesh colors must be finite")
            if np.issubdtype(raw_colors.dtype, np.floating):
                if np.all((raw_colors >= 0.0) & (raw_colors <= 1.0)):
                    raw_colors = np.rint(raw_colors * 255.0)
                elif not np.all(raw_colors == np.rint(raw_colors)):
                    raise ContractError(
                        "float colors outside [0, 1] must be integral [0, 255]"
                    )
            if np.any((raw_colors < 0) | (raw_colors > 255)):
                raise ContractError("mesh colors must lie in [0, 255]")
            colors = _readonly_array(raw_colors, dtype=np.uint8)
            if colors.ndim != 2 or colors.shape[0] != len(vertices):
                raise ContractError("mesh colors must have one row per vertex")
            if colors.shape[1] not in {3, 4}:
                raise ContractError("mesh colors must be RGB or RGBA")
            object.__setattr__(self, "colors", colors)


@dataclass(frozen=True, slots=True)
class CanonicalMeshRecord(JsonContract):
    artifact: FileArtifact
    metadata_artifact: FileArtifact
    vertex_count: int
    face_count: int
    coordinate: CoordinateMetadata
    vertex_color_format: str
    face_indexing: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    conversion_from_raw_version: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "vertex_count",
            _canonical_int(self.vertex_count, "mesh vertex_count"),
        )
        object.__setattr__(
            self, "face_count", _canonical_int(self.face_count, "mesh face_count")
        )
        minimum = tuple(
            _canonical_float(item, "mesh bounds_min") for item in self.bounds_min
        )
        maximum = tuple(
            _canonical_float(item, "mesh bounds_max") for item in self.bounds_max
        )
        if len(minimum) != 3 or len(maximum) != 3:
            raise ContractError("mesh bounds must contain three values")
        object.__setattr__(self, "bounds_min", minimum)
        object.__setattr__(self, "bounds_max", maximum)
        if self.vertex_count < 3 or self.face_count < 1:
            raise ContractError("canonical mesh has insufficient vertices or faces")
        if not self.vertex_color_format or not self.face_indexing:
            raise ContractError("mesh color and face-index formats must be declared")
        if any(high < low for low, high in zip(minimum, maximum, strict=True)):
            raise ContractError("mesh bounds minimum exceeds maximum")
        if float(np.linalg.norm(np.subtract(maximum, minimum))) <= 0:
            raise ContractError("mesh bounds must define a non-degenerate box")
        if not self.conversion_from_raw_version:
            raise ContractError("mesh conversion version must be declared")
