"""Versioned contracts for fixed-association OA/SG surface evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from cog4d.contracts.geometry import ArrayArtifact, FileArtifact, PointCloudArtifact
from cog4d.contracts.grounding import SimilarityTransform
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    JsonValue,
    validate_schema_version,
    validate_sha256,
)

GT_EVALUATION_SCHEMA_VERSION = "cog4d_evaluation_gt_v1"
EVALUATION_RESULTS_SCHEMA_VERSION = "cog4d_evaluation_results_v1"
EVALUATION_RUN_SCHEMA_VERSION = "cog4d_evaluation_run_v1"
PAPER_MO_RH_PROTOCOL = "aaai_mo_rh_oa1_sg3_v2"
PAPER_V2X_PROTOCOL = "aaai_v2x_oa20_sg40_v2"
GT_SUPPORTED_PROTOCOL = "proxy_gt_supported_oa1_sg3_v1"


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


def _nonempty(value: str, name: str) -> None:
    if not value or value.strip() != value:
        raise ContractError(f"{name} must be a non-empty trimmed string")


@dataclass(frozen=True, slots=True)
class EvaluationProtocol(JsonContract):
    """Named, pinned thresholds with backward-compatible legacy serialization."""

    oa_threshold_m: float = 0.01
    sg_threshold_m: float = 0.05
    surface_sample_count: int = 10000
    alignment_sample_count: int = 4096
    alignment_max_iterations: int = 50
    alignment_tolerance: float = 1e-7
    alignment_trim_fraction: float = 0.9
    nn_chunk_size: int = 1024
    random_seed: int = 0
    protocol_id: str | None = None
    sg_alignment_method: str | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.protocol_id is None:
            result.pop("protocol_id")
        if self.sg_alignment_method is None:
            result.pop("sg_alignment_method")
        return result

    def __post_init__(self) -> None:
        if self.sg_alignment_method not in {None, "static_paired_trimmed_v1"}:
            raise ContractError("unknown SG alignment method")
        for name in ("surface_sample_count", "alignment_sample_count"):
            object.__setattr__(self, name, _canonical_int(getattr(self, name), name))
            if getattr(self, name) < 3:
                raise ContractError(f"{name} must be at least 3")
        for name in ("alignment_max_iterations", "nn_chunk_size"):
            object.__setattr__(self, name, _canonical_int(getattr(self, name), name))
            if getattr(self, name) < 1:
                raise ContractError(f"{name} must be positive")
        object.__setattr__(
            self, "random_seed", _canonical_int(self.random_seed, "random_seed")
        )
        if self.random_seed < 0:
            raise ContractError("random_seed must be non-negative")
        for name in (
            "oa_threshold_m",
            "sg_threshold_m",
            "alignment_tolerance",
            "alignment_trim_fraction",
        ):
            object.__setattr__(self, name, _canonical_float(getattr(self, name), name))
        if self.protocol_id is None:
            thresholds = (0.01, 0.05)
        elif self.protocol_id in {PAPER_MO_RH_PROTOCOL, GT_SUPPORTED_PROTOCOL}:
            thresholds = (0.01, 0.03)
        elif self.protocol_id == PAPER_V2X_PROTOCOL:
            thresholds = (0.20, 0.40)
        else:
            raise ContractError("unknown evaluation protocol_id")
        if not np.isclose(self.oa_threshold_m, thresholds[0], rtol=0.0, atol=1e-12):
            raise ContractError(f"OA threshold is pinned to {thresholds[0]} m")
        if not np.isclose(self.sg_threshold_m, thresholds[1], rtol=0.0, atol=1e-12):
            raise ContractError(f"SG threshold is pinned to {thresholds[1]} m")
        if self.alignment_tolerance <= 0.0:
            raise ContractError("alignment_tolerance must be positive")
        if not 0.5 <= self.alignment_trim_fraction <= 1.0:
            raise ContractError("alignment_trim_fraction must lie in [0.5, 1]")


@dataclass(frozen=True, slots=True)
class GroundTruthObservation(JsonContract):
    object_id: str
    frame_id: str
    frame_index: int
    point_cloud: PointCloudArtifact

    def __post_init__(self) -> None:
        _nonempty(self.object_id, "object_id")
        _nonempty(self.frame_id, "frame_id")
        validate_path_component(self.object_id, "object_id")
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        if self.frame_index < 0 or self.point_cloud.point_count < 3:
            raise ContractError("GT observation requires a valid frame and point set")


@dataclass(frozen=True, slots=True)
class GroundTruthObject(JsonContract):
    object_id: str
    observations: tuple[GroundTruthObservation, ...]

    def __post_init__(self) -> None:
        _nonempty(self.object_id, "object_id")
        validate_path_component(self.object_id, "object_id")
        object.__setattr__(self, "observations", tuple(self.observations))
        if not self.observations:
            raise ContractError("GT object requires observations")
        if any(item.object_id != self.object_id for item in self.observations):
            raise ContractError("GT observation object identity mismatch")
        keys = tuple((item.frame_index, item.frame_id) for item in self.observations)
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ContractError("GT observations require unique ascending frames")


@dataclass(frozen=True, slots=True)
class FixedTrackAssociation(JsonContract):
    object_id: str
    predicted_track_uid: str

    def __post_init__(self) -> None:
        for name in ("object_id", "predicted_track_uid"):
            _nonempty(getattr(self, name), name)
            validate_path_component(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class StaticAlignmentPairs(JsonContract):
    """Ordered static correspondences bound to one prediction run."""

    prediction_manifest_sha256: str
    prediction_points: PointCloudArtifact
    reference_points: PointCloudArtifact

    def __post_init__(self) -> None:
        validate_sha256(self.prediction_manifest_sha256, "prediction_manifest_sha256")
        if (
            self.prediction_points.point_count < 3
            or self.prediction_points.point_count != self.reference_points.point_count
        ):
            raise ContractError("static alignment pairs require equal counts >= 3")


@dataclass(frozen=True, slots=True)
class GroundTruthSequence(JsonContract):
    sequence_id: str
    static_anchor: PointCloudArtifact
    objects: tuple[GroundTruthObject, ...]
    associations: tuple[FixedTrackAssociation, ...]
    static_alignment_pairs: StaticAlignmentPairs | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.static_alignment_pairs is None:
            result.pop("static_alignment_pairs")
        return result

    def __post_init__(self) -> None:
        _nonempty(self.sequence_id, "sequence_id")
        object.__setattr__(self, "objects", tuple(self.objects))
        object.__setattr__(self, "associations", tuple(self.associations))
        if self.static_anchor.point_count < 3 or not self.objects:
            raise ContractError("GT sequence requires static and object geometry")
        object_ids = tuple(item.object_id for item in self.objects)
        association_ids = tuple(item.object_id for item in self.associations)
        track_uids = tuple(item.predicted_track_uid for item in self.associations)
        if len(object_ids) != len(set(object_ids)):
            raise ContractError("GT object IDs must be unique")
        if set(association_ids) != set(object_ids):
            raise ContractError("fixed associations must cover every GT object")
        if len(association_ids) != len(set(association_ids)):
            raise ContractError("each GT object must have one fixed association")
        if len(track_uids) != len(set(track_uids)):
            raise ContractError("predicted track associations must be one-to-one")
        coordinate = self.static_anchor.coordinate
        if (
            self.static_alignment_pairs is not None
            and self.static_alignment_pairs.reference_points.coordinate != coordinate
        ):
            raise ContractError("static pair reference coordinate differs from GT")
        if coordinate.units not in {"m", "meter", "meters"}:
            raise ContractError("GT geometry must use metric units")
        for obj in self.objects:
            if any(
                obs.point_cloud.coordinate != coordinate for obs in obj.observations
            ):
                raise ContractError(
                    "all GT point sets must share one coordinate system"
                )


@dataclass(frozen=True, slots=True)
class EvaluationGroundTruthManifest(JsonContract):
    dataset_id: str
    sequences: tuple[GroundTruthSequence, ...]
    schema_version: str = GT_EVALUATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_schema_version(self.schema_version, GT_EVALUATION_SCHEMA_VERSION)
        _nonempty(self.dataset_id, "dataset_id")
        object.__setattr__(self, "sequences", tuple(self.sequences))
        if not self.sequences:
            raise ContractError("evaluation GT requires sequences")
        ids = tuple(item.sequence_id for item in self.sequences)
        if len(ids) != len(set(ids)):
            raise ContractError("GT sequence IDs must be unique")


@dataclass(frozen=True, slots=True)
class SurfaceMetrics(JsonContract):
    precision: float
    recall: float
    fscore: float

    def __post_init__(self) -> None:
        for name in ("precision", "recall", "fscore"):
            object.__setattr__(self, name, _canonical_float(getattr(self, name), name))
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ContractError(f"{name} must lie in [0, 1]")

    @classmethod
    def zero(cls) -> SurfaceMetrics:
        return cls(0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class AlignmentEstimate(JsonContract):
    transform: SimilarityTransform
    iterations: int
    converged: bool
    mean_distance: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "iterations", _canonical_int(self.iterations, "iterations")
        )
        object.__setattr__(
            self, "mean_distance", _canonical_float(self.mean_distance, "mean_distance")
        )
        if self.iterations < 0 or self.mean_distance < 0.0:
            raise ContractError("invalid alignment statistics")


@dataclass(frozen=True, slots=True)
class ObservationEvaluation(JsonContract):
    sequence_id: str
    object_id: str
    predicted_track_uid: str
    frame_id: str
    frame_index: int
    status: str
    oa: SurfaceMetrics
    sg: SurfaceMetrics
    oa_alignment: AlignmentEstimate | None
    reference_points: ArrayArtifact
    prediction_points: ArrayArtifact | None
    visibility: FileArtifact | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.visibility is None:
            result.pop("visibility")
        return result

    def __post_init__(self) -> None:
        for name in ("sequence_id", "object_id", "predicted_track_uid", "frame_id"):
            _nonempty(getattr(self, name), name)
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        if self.status not in {"evaluated", "missing_prediction", "alignment_failed"}:
            raise ContractError("invalid observation evaluation status")
        if self.status == "evaluated" and self.oa_alignment is None:
            raise ContractError("evaluated observation requires OA alignment")
        if len(self.reference_points.shape) != 2 or self.reference_points.shape[1] != 3:
            raise ContractError("reference_points must have shape [N, 3]")
        if self.status == "missing_prediction" and self.prediction_points is not None:
            raise ContractError("missing prediction cannot declare prediction_points")
        if self.status != "missing_prediction" and self.prediction_points is None:
            raise ContractError("present prediction requires prediction_points")
        if self.prediction_points is not None and (
            len(self.prediction_points.shape) != 2
            or self.prediction_points.shape[1] != 3
        ):
            raise ContractError("prediction_points must have shape [N, 3]")
        if self.status != "evaluated" and (
            self.oa != SurfaceMetrics.zero() or self.sg != SurfaceMetrics.zero()
        ):
            raise ContractError("missing/failed observations must score zero")
        if self.status != "evaluated" and self.visibility is not None:
            raise ContractError("missing/failed observations cannot have visibility")


@dataclass(frozen=True, slots=True)
class TrackEvaluation(JsonContract):
    sequence_id: str
    object_id: str
    predicted_track_uid: str
    observation_count: int
    oa: SurfaceMetrics
    sg: SurfaceMetrics

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "observation_count",
            _canonical_int(self.observation_count, "observation_count"),
        )
        if self.observation_count < 1:
            raise ContractError("track aggregate requires observations")


@dataclass(frozen=True, slots=True)
class SequenceEvaluation(JsonContract):
    sequence_id: str
    track_count: int
    oa: SurfaceMetrics
    sg: SurfaceMetrics

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "track_count", _canonical_int(self.track_count, "track_count")
        )
        if self.track_count < 1:
            raise ContractError("sequence aggregate requires tracks")


@dataclass(frozen=True, slots=True)
class DatasetEvaluation(JsonContract):
    dataset_id: str
    sequence_count: int
    oa: SurfaceMetrics
    sg: SurfaceMetrics

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sequence_count",
            _canonical_int(self.sequence_count, "sequence_count"),
        )
        if self.sequence_count < 1:
            raise ContractError("dataset aggregate requires sequences")


@dataclass(frozen=True, slots=True)
class SequenceAlignment(JsonContract):
    sequence_id: str
    static_alignment: AlignmentEstimate
    prediction_static_points: ArrayArtifact
    reference_static_points: ArrayArtifact

    def __post_init__(self) -> None:
        for name in ("prediction_static_points", "reference_static_points"):
            artifact = getattr(self, name)
            if len(artifact.shape) != 2 or artifact.shape[1] != 3:
                raise ContractError(f"{name} must have shape [N, 3]")


@dataclass(frozen=True, slots=True)
class PredictionInputRecord(JsonContract):
    sequence_id: str
    full_run_manifest: FileArtifact
    full_scene_manifest: FileArtifact


@dataclass(frozen=True, slots=True)
class EvaluationResults(JsonContract):
    dataset_id: str
    protocol: EvaluationProtocol
    observations: tuple[ObservationEvaluation, ...]
    tracks: tuple[TrackEvaluation, ...]
    sequences: tuple[SequenceEvaluation, ...]
    sequence_alignments: tuple[SequenceAlignment, ...]
    dataset: DatasetEvaluation
    ground_truth_manifest_sha256: str
    prediction_manifest_sha256s: tuple[str, ...]
    schema_version: str = EVALUATION_RESULTS_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_schema_version(self.schema_version, EVALUATION_RESULTS_SCHEMA_VERSION)
        for name in ("observations", "tracks", "sequences", "sequence_alignments"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        validate_sha256(
            self.ground_truth_manifest_sha256, "ground_truth_manifest_sha256"
        )
        object.__setattr__(
            self, "prediction_manifest_sha256s", tuple(self.prediction_manifest_sha256s)
        )
        for digest in self.prediction_manifest_sha256s:
            validate_sha256(digest, "prediction_manifest_sha256")
        if self.dataset.dataset_id != self.dataset_id:
            raise ContractError("dataset aggregate identity mismatch")


@dataclass(frozen=True, slots=True)
class EvaluationRunManifest(JsonContract):
    dataset_id: str
    protocol: EvaluationProtocol
    config_hash: str
    ground_truth_manifest: FileArtifact
    predictions: tuple[PredictionInputRecord, ...]
    results: FileArtifact
    schema_version: str = EVALUATION_RUN_SCHEMA_VERSION
    visibility_support: FileArtifact | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.visibility_support is None:
            result.pop("visibility_support")
        return result

    def __post_init__(self) -> None:
        validate_schema_version(self.schema_version, EVALUATION_RUN_SCHEMA_VERSION)
        if (self.protocol.protocol_id == GT_SUPPORTED_PROTOCOL) != (
            self.visibility_support is not None
        ):
            raise ContractError("GT-supported protocol requires visibility support")
        validate_sha256(self.config_hash, "config_hash")
        object.__setattr__(self, "predictions", tuple(self.predictions))
        if not self.predictions:
            raise ContractError("evaluation run requires predictions")
        ids = tuple(item.sequence_id for item in self.predictions)
        if len(ids) != len(set(ids)):
            raise ContractError("prediction sequence IDs must be unique")
