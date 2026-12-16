"""Pair matching and lifted object-to-scene correspondence contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral, Real

import numpy as np

from cog4d.contracts.geometry import (
    ArrayArtifact,
    BackendProvenance,
    CoordinateMetadata,
    FileArtifact,
)
from cog4d.contracts.grounding import SimilarityTransform
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.pixels import PixelCenterConvention, PixelGridMetadata
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    validate_schema_version,
    validate_sha256,
)

PAIR_MATCH_REQUEST_SCHEMA_VERSION = "cog4d_pair_match_request_v2"
PAIR_MATCH_PAYLOAD_SCHEMA_VERSION = "cog4d_pair_match_payload_v2"
CORRESPONDENCE_HYPOTHESIS_SCHEMA_VERSION = "cog4d_correspondence_hypothesis_v1"


class RenderInitializationSource(StrEnum):
    """Controlled provenance for the Sim(3) used to render a match candidate."""

    LEGACY_EXTENT_CENTER = "legacy_extent_center_v1"
    COMPLETION_REFERENCE_DELTA_RECENTER = "completion_reference_delta_recenter_v1"
    SAM3D_STAGE1_POSE_EXTENT_RENDER_SEED = (
        "sam3d_stage1_pose_extent_render_seed_v1"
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


def _canonical_pixel(value: tuple[float, float], name: str) -> tuple[float, float]:
    if not isinstance(value, tuple | list):
        raise ContractError(f"{name} must contain two coordinates")
    result = tuple(_canonical_float(item, name) for item in value)
    if len(result) != 2:
        raise ContractError(f"{name} must contain two coordinates")
    return result[0], result[1]


def _artifact_dtype(artifact: ArrayArtifact, name: str) -> np.dtype[np.generic]:
    try:
        return np.dtype(artifact.dtype)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{name} declares an invalid dtype") from error


def _require_boolean_artifact(artifact: ArrayArtifact, name: str) -> None:
    if _artifact_dtype(artifact, name) != np.dtype(np.bool_):
        raise ContractError(f"{name} must use a boolean dtype")


def _require_floating_artifact(artifact: ArrayArtifact, name: str) -> None:
    if not np.issubdtype(_artifact_dtype(artifact, name), np.floating):
        raise ContractError(f"{name} must use a floating-point dtype")


def _validate_identity(
    *,
    sequence_id: str,
    track_uid: str,
    frame_id: str,
    frame_index: int,
    candidate_index: int,
) -> None:
    for name, value in (
        ("sequence_id", sequence_id),
        ("track_uid", track_uid),
        ("frame_id", frame_id),
    ):
        if not isinstance(value, str) or not value or value.strip() != value:
            raise ContractError(f"{name} must be a non-empty trimmed string")
    validate_path_component(track_uid, "track_uid")
    if frame_index < 0 or candidate_index < 0:
        raise ContractError("frame_index and candidate_index must be non-negative")


def _validate_pixel_in_grid(
    pixel: tuple[float, float], grid: PixelGridMetadata, name: str
) -> None:
    first, second = pixel
    width, height = grid.processed_resolution
    if grid.pixel_index_convention.value.endswith("_xy"):
        x_coordinate, y_coordinate = first, second
    else:
        y_coordinate, x_coordinate = first, second
    offset = (
        0.5
        if grid.pixel_center_convention is PixelCenterConvention.HALF_INTEGER
        else 0.0
    )
    if not (
        offset <= x_coordinate <= width - 1 + offset
        and offset <= y_coordinate <= height - 1 + offset
    ):
        raise ContractError(f"{name} lies outside its processed pixel grid")


@dataclass(frozen=True, slots=True)
class PairMatchRequest(JsonContract):
    """One real-observation versus canonical-render matching request."""

    sequence_id: str
    track_uid: str
    frame_id: str
    frame_index: int
    candidate_index: int
    observation_image: FileArtifact
    rendering_image: FileArtifact
    observation_grid: PixelGridMetadata
    rendering_grid: PixelGridMetadata
    render_initialization: SimilarityTransform
    render_initialization_source: RenderInitializationSource | str
    observation_mask: ArrayArtifact | None = None
    rendering_validity: ArrayArtifact | None = None
    schema_version: str = PAIR_MATCH_REQUEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        object.__setattr__(
            self,
            "candidate_index",
            _canonical_int(self.candidate_index, "candidate_index"),
        )
        validate_schema_version(self.schema_version, PAIR_MATCH_REQUEST_SCHEMA_VERSION)
        _validate_identity(
            sequence_id=self.sequence_id,
            track_uid=self.track_uid,
            frame_id=self.frame_id,
            frame_index=self.frame_index,
            candidate_index=self.candidate_index,
        )
        if not isinstance(self.observation_image, FileArtifact):
            raise ContractError("observation_image must be a FileArtifact")
        if not isinstance(self.rendering_image, FileArtifact):
            raise ContractError("rendering_image must be a FileArtifact")
        if not isinstance(
            self.observation_image.media_type, str
        ) or not self.observation_image.media_type.startswith("image/"):
            raise ContractError("observation_image must declare an image media type")
        if not isinstance(
            self.rendering_image.media_type, str
        ) or not self.rendering_image.media_type.startswith("image/"):
            raise ContractError("rendering_image must declare an image media type")
        if not isinstance(self.observation_grid, PixelGridMetadata):
            raise ContractError("observation_grid must be PixelGridMetadata")
        if not isinstance(self.rendering_grid, PixelGridMetadata):
            raise ContractError("rendering_grid must be PixelGridMetadata")
        if self.observation_mask is not None and not isinstance(
            self.observation_mask, ArrayArtifact
        ):
            raise ContractError("observation_mask must be an ArrayArtifact")
        if self.rendering_validity is not None and not isinstance(
            self.rendering_validity, ArrayArtifact
        ):
            raise ContractError("rendering_validity must be an ArrayArtifact")
        expected_observation_shape = tuple(
            reversed(self.observation_grid.processed_resolution)
        )
        expected_rendering_shape = tuple(
            reversed(self.rendering_grid.processed_resolution)
        )
        if self.observation_mask is not None and self.observation_mask.shape not in {
            expected_observation_shape,
            (*expected_observation_shape, 1),
        }:
            raise ContractError("observation_mask shape must match observation grid")
        if self.observation_mask is not None:
            _require_boolean_artifact(self.observation_mask, "observation_mask")
        if (
            self.rendering_validity is not None
            and self.rendering_validity.shape
            not in {expected_rendering_shape, (*expected_rendering_shape, 1)}
        ):
            raise ContractError("rendering_validity shape must match rendering grid")
        if self.rendering_validity is not None:
            _require_boolean_artifact(self.rendering_validity, "rendering_validity")
        if not isinstance(self.render_initialization, SimilarityTransform):
            raise ContractError("render_initialization must be a SimilarityTransform")
        try:
            source = RenderInitializationSource(self.render_initialization_source)
        except (TypeError, ValueError) as error:
            allowed = ", ".join(item.value for item in RenderInitializationSource)
            raise ContractError(
                f"render_initialization_source must be one of: {allowed}"
            ) from error
        object.__setattr__(self, "render_initialization_source", source)


@dataclass(frozen=True, slots=True)
class PixelMatch(JsonContract):
    observation_pixel: tuple[float, float]
    rendering_pixel: tuple[float, float]
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "observation_pixel",
            _canonical_pixel(self.observation_pixel, "observation_pixel"),
        )
        object.__setattr__(
            self,
            "rendering_pixel",
            _canonical_pixel(self.rendering_pixel, "rendering_pixel"),
        )
        object.__setattr__(
            self, "confidence", _canonical_float(self.confidence, "confidence")
        )
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("match confidence must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class PairMatchPayload(JsonContract):
    """Matcher output retaining the complete request and backend provenance."""

    request: PairMatchRequest
    matches: tuple[PixelMatch, ...]
    backend: BackendProvenance
    schema_version: str = PAIR_MATCH_PAYLOAD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "matches", tuple(self.matches))
        validate_schema_version(self.schema_version, PAIR_MATCH_PAYLOAD_SCHEMA_VERSION)
        if not isinstance(self.request, PairMatchRequest):
            raise ContractError("pair-match payload request has the wrong type")
        if not isinstance(self.backend, BackendProvenance):
            raise ContractError("pair-match payload backend has the wrong type")
        if any(not isinstance(match, PixelMatch) for match in self.matches):
            raise ContractError("pair-match payload contains a non-PixelMatch item")
        for match in self.matches:
            _validate_pixel_in_grid(
                match.observation_pixel,
                self.request.observation_grid,
                "observation_pixel",
            )
            _validate_pixel_in_grid(
                match.rendering_pixel,
                self.request.rendering_grid,
                "rendering_pixel",
            )


@dataclass(frozen=True, slots=True)
class CorrespondenceHypothesis(JsonContract):
    """One candidate view's lifted canonical-to-scene 3D correspondences."""

    sequence_id: str
    track_uid: str
    frame_id: str
    frame_index: int
    candidate_index: int
    canonical_points: ArrayArtifact
    scene_points: ArrayArtifact
    weights: ArrayArtifact
    canonical_coordinate: CoordinateMetadata
    scene_coordinate: CoordinateMetadata
    support_count: int
    mean_confidence: float
    pair_match_payload_sha256: str
    backend: BackendProvenance
    schema_version: str = CORRESPONDENCE_HYPOTHESIS_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        object.__setattr__(
            self,
            "candidate_index",
            _canonical_int(self.candidate_index, "candidate_index"),
        )
        object.__setattr__(
            self,
            "support_count",
            _canonical_int(self.support_count, "support_count"),
        )
        object.__setattr__(
            self,
            "mean_confidence",
            _canonical_float(self.mean_confidence, "mean_confidence"),
        )
        validate_schema_version(
            self.schema_version, CORRESPONDENCE_HYPOTHESIS_SCHEMA_VERSION
        )
        _validate_identity(
            sequence_id=self.sequence_id,
            track_uid=self.track_uid,
            frame_id=self.frame_id,
            frame_index=self.frame_index,
            candidate_index=self.candidate_index,
        )
        for name, value in (
            ("canonical_points", self.canonical_points),
            ("scene_points", self.scene_points),
            ("weights", self.weights),
        ):
            if not isinstance(value, ArrayArtifact):
                raise ContractError(f"{name} must be an ArrayArtifact")
        if not isinstance(self.backend, BackendProvenance):
            raise ContractError("correspondence backend has the wrong type")
        if not isinstance(self.canonical_coordinate, CoordinateMetadata):
            raise ContractError("canonical_coordinate has the wrong type")
        if not isinstance(self.scene_coordinate, CoordinateMetadata):
            raise ContractError("scene_coordinate has the wrong type")
        if not isinstance(self.pair_match_payload_sha256, str):
            raise ContractError("pair_match_payload_sha256 must be a string")
        validate_sha256(self.pair_match_payload_sha256, "pair_match_payload_sha256")
        if self.support_count <= 0:
            raise ContractError("correspondence support_count must be positive")
        expected_points_shape = (self.support_count, 3)
        if self.canonical_points.shape != expected_points_shape:
            raise ContractError("canonical_points must have shape [support_count, 3]")
        if self.scene_points.shape != expected_points_shape:
            raise ContractError("scene_points must have shape [support_count, 3]")
        _require_floating_artifact(self.canonical_points, "canonical_points")
        _require_floating_artifact(self.scene_points, "scene_points")
        if self.weights.shape not in {
            (self.support_count,),
            (self.support_count, 1),
        }:
            raise ContractError("weights must have one value per correspondence")
        _require_floating_artifact(self.weights, "weights")
        if not 0.0 <= self.mean_confidence <= 1.0:
            raise ContractError("mean_confidence must be in [0, 1]")
