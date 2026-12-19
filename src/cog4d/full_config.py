"""Configuration schema for the complete COG4D pipeline."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from numbers import Integral, Real
from typing import TypeVar, cast

from cog4d.config import (
    BackendConfig,
    Cog4DConfig,
    backend_config_from_mapping,
    cog4d_config_from_mapping,
    config_hash,
)

_T = TypeVar("_T")


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class RenderingConfig:
    """Candidate-view rendering policy for canonical objects."""

    candidate_yaw_degrees: tuple[float, ...] = (0.0, -35.0, 35.0)
    min_visible_points: int = 64
    coarse_placement_source: str = "legacy_extent"
    candidate_render_workers: int = 1
    observation_render_workers: int = 1
    render_chunk_size: int = 131_072
    max_surface_samples: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "min_visible_points",
            _positive_int(self.min_visible_points, "min_visible_points"),
        )
        render_workers = _positive_int(
            self.candidate_render_workers,
            "candidate_render_workers",
        )
        if render_workers > 2:
            raise ValueError("candidate_render_workers must be 1 or 2")
        object.__setattr__(self, "candidate_render_workers", render_workers)
        observation_workers = _positive_int(
            self.observation_render_workers,
            "observation_render_workers",
        )
        if observation_workers > 16:
            raise ValueError("observation_render_workers must be at most 16")
        object.__setattr__(
            self,
            "observation_render_workers",
            observation_workers,
        )
        object.__setattr__(
            self,
            "render_chunk_size",
            _positive_int(self.render_chunk_size, "render_chunk_size"),
        )
        if isinstance(self.max_surface_samples, bool) or not isinstance(
            self.max_surface_samples, Integral
        ):
            raise TypeError("max_surface_samples must be an integer")
        if self.max_surface_samples < 0:
            raise ValueError("max_surface_samples must be non-negative")
        if 0 < self.max_surface_samples < self.min_visible_points:
            raise ValueError(
                "max_surface_samples must be zero or at least min_visible_points"
            )
        object.__setattr__(
            self,
            "max_surface_samples",
            int(self.max_surface_samples),
        )
        yaws = tuple(
            _finite_float(value, "candidate_yaw_degrees")
            for value in self.candidate_yaw_degrees
        )
        if not yaws or len(yaws) != len(set(yaws)):
            raise ValueError("candidate_yaw_degrees must be non-empty and unique")
        object.__setattr__(self, "candidate_yaw_degrees", yaws)
        source = str(self.coarse_placement_source).strip().lower()
        if source not in {"legacy_extent", "completion_reference"}:
            raise ValueError(
                "coarse_placement_source must be legacy_extent or completion_reference"
            )
        object.__setattr__(self, "coarse_placement_source", source)


@dataclass(frozen=True, slots=True)
class PoseInitializationConfig:
    """Scale-free policy for obtaining per-observation object pose cues."""

    source: str = "completion_reference_delta_recenter"
    canonical_gauge_verified: bool = False
    frame_stride: int = 1
    stage1_inference_steps: int = 12
    failure_policy: str = "skip"
    render_scale_policy: str = "foreground_extent"
    cache_enabled: bool = True

    def __post_init__(self) -> None:
        source = str(self.source).strip().lower()
        supported_sources = {
            "completion_reference_delta_recenter",
            "sam3d_stage1_per_observation",
        }
        if source not in supported_sources:
            raise ValueError(f"source must be one of {sorted(supported_sources)}")
        object.__setattr__(self, "source", source)
        if not isinstance(self.canonical_gauge_verified, bool):
            raise TypeError("canonical_gauge_verified must be boolean")
        object.__setattr__(
            self,
            "frame_stride",
            _positive_int(self.frame_stride, "frame_stride"),
        )
        object.__setattr__(
            self,
            "stage1_inference_steps",
            _positive_int(self.stage1_inference_steps, "stage1_inference_steps"),
        )
        failure_policy = str(self.failure_policy).strip().lower()
        if failure_policy not in {"skip", "fail"}:
            raise ValueError("failure_policy must be skip or fail")
        object.__setattr__(self, "failure_policy", failure_policy)
        render_scale_policy = str(self.render_scale_policy).strip().lower()
        if render_scale_policy != "foreground_extent":
            raise ValueError("render_scale_policy must be foreground_extent")
        object.__setattr__(self, "render_scale_policy", render_scale_policy)
        if not isinstance(self.cache_enabled, bool):
            raise TypeError("cache_enabled must be boolean")
        if source == "sam3d_stage1_per_observation":
            if not self.canonical_gauge_verified:
                raise ValueError(
                    "sam3d_stage1_per_observation requires "
                    "canonical_gauge_verified=true"
                )
            if self.frame_stride != 1:
                raise ValueError(
                    "frame_stride must be 1 for sam3d_stage1_per_observation"
                )


@dataclass(frozen=True, slots=True)
class GroundingConfig:
    """Robust track-level scale, pose, and hypothesis-refinement policy."""

    selection_algorithm: str = "trajectory_conditioned_viterbi_v1"
    max_iterations: int = 8
    min_correspondences: int = 12
    inlier_threshold: float = 0.05
    huber_delta: float = 0.05
    scale_min: float = 0.05
    scale_max: float = 20.0
    temporal_translation_weight: float = 0.05
    temporal_rotation_weight: float = 0.05
    temporal_translation_delta: float = 0.05
    temporal_rotation_delta: float = 0.05
    hypothesis_state_weight: float = 0.25
    hypothesis_transition_weight: float = 0.75
    hypothesis_translation_scale: float = 0.03
    hypothesis_rotation_scale: float = 0.35
    convergence_tolerance: float = 1e-5
    reassign_hypotheses: bool = True
    scale_mode: str = "shared"

    @property
    def refines_scene(self) -> bool:
        return self.selection_algorithm == "direct_completion_scene_v1"

    def sparse_solver(self) -> GroundingConfig:
        """Use the same sparse initialization before and after any mesh change."""
        if self.refines_scene:
            return replace(self, selection_algorithm="direct_current_state_argmin_v1")
        return self

    @property
    def refines_canonical_axes(self) -> bool:
        return self.selection_algorithm == "direct_completion_neighbor_shape_v1"

    @property
    def uses_neighbor_centroid(self) -> bool:
        return self.selection_algorithm == "direct_completion_neighbor_centroid_v1"

    @property
    def uses_dense_support(self) -> bool:
        return (
            self.refines_canonical_axes
            or self.uses_neighbor_centroid
            or self.selection_algorithm in {
                "direct_completion_dense_v1",
                "direct_completion_centroid_v1",
                "direct_completion_neighbor_v1",
            }
        )

    @property
    def uses_axis_correction(self) -> bool:
        return self.selection_algorithm in {
            "direct_completion_axis_v1",
            "direct_completion_lateral_v1",
        }

    @property
    def uses_completion_seed(self) -> bool:
        if self.uses_dense_support or self.uses_axis_correction:
            return True
        return self.selection_algorithm in {
            "direct_completion_seed_v1",
            "direct_completion_balanced_v1",
            "direct_completion_interval_v1",
            "direct_completion_support_v1",
        }

    def __post_init__(self) -> None:
        if not isinstance(self.reassign_hypotheses, bool):
            raise TypeError("reassign_hypotheses must be boolean")
        if self.scale_mode not in {"shared", "per_observation"}:
            raise ValueError("scale_mode must be shared or per_observation")
        selection_algorithm = str(self.selection_algorithm).strip().lower()
        supported_selection = {
            "direct_current_state_argmin_v1",
            "direct_current_state_argmin_v2",
            "direct_motion_seed_v2",
            "direct_robust_scale_v1",
            "direct_rms_scale_v1",
            "direct_completion_seed_v1",
            "direct_completion_dense_v1",
            "direct_completion_centroid_v1",
            "direct_completion_neighbor_v1",
            "direct_completion_neighbor_shape_v1",
            "direct_completion_neighbor_centroid_v1",
            "direct_completion_scene_v1",
            "direct_completion_balanced_v1",
            "direct_completion_interval_v1",
            "direct_completion_support_v1",
            "direct_completion_axis_v1",
            "direct_completion_lateral_v1",
            "direct_joint_gn_v1",
            "trajectory_conditioned_viterbi_v1",
        }
        if selection_algorithm not in supported_selection:
            raise ValueError(
                f"selection_algorithm must be one of {sorted(supported_selection)}"
            )
        object.__setattr__(self, "selection_algorithm", selection_algorithm)
        if self.refines_scene and self.scale_mode != "shared":
            raise ValueError("Rigid scene refinement requires a shared scale")
        if selection_algorithm == "direct_rms_scale_v1" and self.scale_mode != "shared":
            raise ValueError("The RMS scale estimator requires a shared scale")
        if selection_algorithm == "direct_joint_gn_v1" and self.scale_mode != "shared":
            raise ValueError("Joint Gauss-Newton requires a shared scale")
        if self.uses_completion_seed:
            if self.scale_mode != "shared":
                raise ValueError("Completion initialization requires a shared scale")
        for name in ("max_iterations", "min_correspondences"):
            object.__setattr__(self, name, _positive_int(getattr(self, name), name))
        for name in (
            "inlier_threshold",
            "huber_delta",
            "scale_min",
            "scale_max",
            "temporal_translation_weight",
            "temporal_rotation_weight",
            "temporal_translation_delta",
            "temporal_rotation_delta",
            "hypothesis_state_weight",
            "hypothesis_transition_weight",
            "hypothesis_translation_scale",
            "hypothesis_rotation_scale",
            "convergence_tolerance",
        ):
            object.__setattr__(self, name, _finite_float(getattr(self, name), name))
        if self.inlier_threshold <= 0.0 or self.huber_delta <= 0.0:
            raise ValueError("robust geometric thresholds must be positive")
        if self.scale_min <= 0.0 or self.scale_max <= self.scale_min:
            raise ValueError("scale bounds must satisfy 0 < min < max")
        for name in (
            "temporal_translation_weight",
            "temporal_rotation_weight",
            "hypothesis_state_weight",
            "hypothesis_transition_weight",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.temporal_translation_delta <= 0.0:
            raise ValueError("temporal_translation_delta must be positive")
        if self.temporal_rotation_delta <= 0.0:
            raise ValueError("temporal_rotation_delta must be positive")
        for name in (
            "hypothesis_translation_scale",
            "hypothesis_rotation_scale",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.convergence_tolerance <= 0.0:
            raise ValueError("convergence_tolerance must be positive")


@dataclass(frozen=True, slots=True)
class CompositionConfig:
    """Object-complete 4D scene output policy."""

    retain_observed_environment: bool = True
    retain_complete_objects: bool = True
    materialize_scene_frames: bool = False
    interpolate_missing_poses: bool = False
    output_formats: tuple[str, ...] = ("ply",)

    def __post_init__(self) -> None:
        for name in (
            "retain_observed_environment",
            "retain_complete_objects",
            "materialize_scene_frames",
            "interpolate_missing_poses",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        formats = tuple(str(value).strip().lower() for value in self.output_formats)
        if not formats or len(formats) != len(set(formats)):
            raise ValueError("output_formats must be non-empty and unique")
        unsupported = sorted(set(formats) - {"ply"})
        if unsupported:
            raise ValueError(f"unsupported scene output formats: {unsupported}")
        object.__setattr__(self, "output_formats", formats)


@dataclass(frozen=True, slots=True)
class FullCog4DConfig:
    """Complete pipeline configuration with a V1-compatible foundation."""

    foundation: Cog4DConfig
    matching: BackendConfig
    pose_initialization: PoseInitializationConfig
    rendering: RenderingConfig
    grounding: GroundingConfig
    composition: CompositionConfig

    def __post_init__(self) -> None:
        if self.matching.kind != "matching":
            raise ValueError("matching backend must declare kind='matching'")
        if type(self.matching.options.get("full_rgb_mask", False)) is not bool:
            raise TypeError("matching.options.full_rgb_mask must be a boolean")
        if (
            self.grounding.uses_completion_seed
            or self.foundation.pipeline.coherent_depth_retry
        ) and (
            self.rendering.coarse_placement_source != "completion_reference"
            or self.pose_initialization.source != "completion_reference_delta_recenter"
        ):
            raise ValueError("Completion initialization requires reference placement")
        if (
            self.pose_initialization.source == "sam3d_stage1_per_observation"
            and self.foundation.completion.name != "sam3d"
        ):
            raise ValueError(
                "sam3d_stage1_per_observation requires the sam3d completion backend"
            )
        if (
            self.rendering.coarse_placement_source == "completion_reference"
            and self.foundation.completion.name != "sam3d"
        ):
            raise ValueError(
                "coarse_placement_source='completion_reference' requires "
                "the sam3d completion backend"
            )


@dataclass(frozen=True, slots=True)
class CorrespondenceConfigIdentity:
    """Semantic identity of matching and candidate rendering together."""

    matching: BackendConfig
    pose_initialization: PoseInitializationConfig
    candidate_yaw_degrees: tuple[float, ...]
    min_visible_points: int
    coarse_placement_source: str
    max_surface_samples: int


def correspondence_config_hash(config: FullCog4DConfig) -> str:
    """Hash every policy that changes correspondence construction."""

    identity = CorrespondenceConfigIdentity(
        matching=config.matching,
        pose_initialization=config.pose_initialization,
        candidate_yaw_degrees=config.rendering.candidate_yaw_degrees,
        min_visible_points=config.rendering.min_visible_points,
        coarse_placement_source=config.rendering.coarse_placement_source,
        max_surface_samples=config.rendering.max_surface_samples,
    )
    policy = config.foundation.pipeline
    recovery: _RetryIdentity
    if policy.reference_fallback or (
        policy.coherent_depth_retry and policy.reference_policy == "sam4d_compat"
    ):
        recovery = _RecoveredReferenceIdentity(
            identity,
            policy.min_confidence,
            policy.matching_fallback_confidence,
            policy.min_support,
            config.grounding.min_correspondences,
            policy.reference_policy,
            policy.retry_failed_matching,
        )
    elif policy.retry_failed_matching or policy.coherent_depth_retry:
        recovery = _RetryIdentity(
            identity,
            policy.min_confidence,
            policy.matching_fallback_confidence,
            policy.min_support,
            config.grounding.min_correspondences,
        )
    else:
        return config_hash(identity)
    if policy.coherent_depth_retry:
        return config_hash(_DepthRetryIdentity(recovery))
    return config_hash(recovery)


@dataclass(frozen=True, slots=True)
class _RetryIdentity:
    """Retry eligibility and acceptance also determine which pairs get rendered."""

    first_pass: CorrespondenceConfigIdentity
    min_confidence: float
    matching_fallback_confidence: float | None
    min_support: int
    min_correspondences: int


@dataclass(frozen=True, slots=True)
class _DepthRetryIdentity:
    policy: _RetryIdentity
    depth_selector: str = "owned_depth_mad_v1"


@dataclass(frozen=True, slots=True)
class _RecoveredReferenceIdentity(_RetryIdentity):
    """The selected fallback frame can change the reference partial."""

    reference_policy: str
    retry_failed_matching: bool


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return cast(Mapping[str, object], value)


def _construct(cls: type[_T], data: Mapping[str, object]) -> _T:
    allowed = {item.name for item in fields(cls) if item.init}  # type: ignore[arg-type]
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {', '.join(unknown)}")
    return cls(**dict(data))


def full_config_from_mapping(data: Mapping[str, object]) -> FullCog4DConfig:
    """Build a complete configuration from a Hydra-compatible mapping."""

    foundation_keys = {"pipeline", "geometry", "tracking", "completion"}
    extra_keys = {
        "matching",
        "pose_initialization",
        "rendering",
        "grounding",
        "composition",
    }
    required = foundation_keys | (extra_keys - {"pose_initialization"})
    missing = sorted(required - set(data))
    unknown = sorted(set(data) - (foundation_keys | extra_keys))
    if missing or unknown:
        raise ValueError(f"full config fields missing={missing}, unknown={unknown}")
    foundation = cog4d_config_from_mapping({key: data[key] for key in foundation_keys})
    return FullCog4DConfig(
        foundation=foundation,
        matching=backend_config_from_mapping(_mapping(data["matching"], "matching")),
        pose_initialization=_construct(
            PoseInitializationConfig,
            _mapping(data.get("pose_initialization", {}), "pose_initialization"),
        ),
        rendering=_construct(RenderingConfig, _mapping(data["rendering"], "rendering")),
        grounding=_construct(GroundingConfig, _mapping(data["grounding"], "grounding")),
        composition=_construct(
            CompositionConfig, _mapping(data["composition"], "composition")
        ),
    )
