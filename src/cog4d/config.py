"""Frozen, dependency-light configuration models for the COG4D V1 pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import sysconfig
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar, cast

_T = TypeVar("_T")


def _require_nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")


def _canonical_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _freeze_value(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item) for item in value)
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("configuration floats must be finite")
        return value
    raise TypeError(
        "configuration options must contain only JSON scalars, mappings, and sequences"
    )


def _freeze_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    frozen: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("configuration mapping keys must be strings")
        frozen[key] = _freeze_value(item)
    return MappingProxyType(frozen)


@dataclass(frozen=True, slots=True)
class BackendSelection:
    """Registry names selected at the three model boundaries."""

    geometry: str = "pi3x"
    tracking: str = "sam3"
    completion: str = "sam3d"

    def __post_init__(self) -> None:
        _require_nonempty(self.geometry, "backends.geometry")
        _require_nonempty(self.tracking, "backends.tracking")
        _require_nonempty(self.completion, "backends.completion")


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Core policy knobs shared by mock and real V1 orchestration."""

    output_root: str = "outputs/cog4d_v1"
    random_seed: int = 0
    foundation_workers: int = 1
    decomposition_workers: int = 1
    backends: BackendSelection = field(default_factory=BackendSelection)
    min_confidence: float = 0.5
    dilation_radius: int = 0
    ownership_enabled: bool = True
    reference_policy: str = "cog4d_quality"
    min_support: int = 200
    min_track_frames: int = 2
    min_consecutive_frames: int = 2
    min_mesh_vertices: int = 100
    min_mesh_faces: int = 100
    allow_partial_failures: bool = False
    matching_fallback_confidence: float | None = None
    retry_failed_matching: bool = False
    reference_fallback: bool = False
    fixed_camera_background: bool = False
    coherent_depth_retry: bool = False
    background_fusion: BackendConfig | None = None
    fusion_min_confidence: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.backends, Mapping):
            object.__setattr__(
                self, "backends", _construct(BackendSelection, self.backends)
            )
        elif not isinstance(self.backends, BackendSelection):
            raise TypeError("backends must be BackendSelection or a mapping")
        _require_nonempty(self.output_root, "output_root")
        for name in (
            "random_seed",
            "foundation_workers",
            "decomposition_workers",
            "dilation_radius",
            "min_support",
            "min_track_frames",
            "min_consecutive_frames",
            "min_mesh_vertices",
            "min_mesh_faces",
        ):
            _require_int(getattr(self, name), name)
        object.__setattr__(
            self,
            "min_confidence",
            _canonical_float(self.min_confidence, "min_confidence"),
        )
        if not isinstance(self.ownership_enabled, bool):
            raise TypeError("ownership_enabled must be boolean")
        if not isinstance(self.allow_partial_failures, bool):
            raise TypeError("allow_partial_failures must be boolean")
        if not isinstance(self.retry_failed_matching, bool):
            raise TypeError("retry_failed_matching must be boolean")
        if not isinstance(self.coherent_depth_retry, bool):
            raise TypeError("coherent_depth_retry must be boolean")
        if self.coherent_depth_retry and (
            self.retry_failed_matching
            or not self.ownership_enabled
            or self.min_support < 3
        ):
            raise ValueError(
                "coherent_depth_retry requires owned masks, min_support >= 3 "
                "and retry_failed_matching disabled"
            )
        if not isinstance(self.reference_fallback, bool):
            raise TypeError("reference_fallback must be boolean")
        if not isinstance(self.fixed_camera_background, bool):
            raise TypeError("fixed_camera_background must be boolean")
        if self.fixed_camera_background and self.backends.geometry not in (
            "pi3",
            "pi3x",
            "mock",
        ):
            raise ValueError("fixed_camera_background requires Pi3, Pi3X or mock")
        if isinstance(self.background_fusion, Mapping):
            object.__setattr__(
                self,
                "background_fusion",
                backend_config_from_mapping(self.background_fusion),
            )
        if self.background_fusion is not None:
            if not self.fixed_camera_background:
                raise ValueError("background_fusion requires fixed_camera_background")
            aux = self.background_fusion
            if not isinstance(aux, BackendConfig) or (
                aux.name != "moge2"
                or aux.kind != "geometry"
                or not aux.checkpoint_sha256
                or aux.dtype != "float32"
            ):
                raise ValueError("Expected pinned float32 MoGe-2 geometry for fusion")
        if self.fusion_min_confidence is not None:
            if self.background_fusion is None:
                raise ValueError("fusion_min_confidence requires background_fusion")
            minimum = _canonical_float(
                self.fusion_min_confidence, "fusion_min_confidence"
            )
            if not 0 <= minimum < 1:
                raise ValueError("fusion_min_confidence must be in [0, 1)")
            object.__setattr__(self, "fusion_min_confidence", minimum)
        if self.reference_fallback and (
            self.matching_fallback_confidence is None
            or not self.ownership_enabled
            or self.reference_policy == "sam4d_compat"
        ):
            raise ValueError(
                "reference_fallback requires a confidence-based reference policy, "
                "owned masks and matching_fallback_confidence"
            )
        if self.retry_failed_matching and (
            self.matching_fallback_confidence is None or not self.ownership_enabled
        ):
            raise ValueError(
                "retry_failed_matching requires owned masks and "
                "matching_fallback_confidence"
            )
        _require_nonempty(self.reference_policy, "reference_policy")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        if self.foundation_workers not in {1, 2}:
            raise ValueError("foundation_workers must be 1 or 2")
        if not 1 <= self.decomposition_workers <= 8:
            raise ValueError("decomposition_workers must be in [1, 8]")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if self.matching_fallback_confidence is not None:
            floor = _canonical_float(
                self.matching_fallback_confidence, "matching_fallback_confidence"
            )
            if not 0 < floor < self.min_confidence:
                raise ValueError(
                    "matching_fallback_confidence must lie in (0, min_confidence)"
                )
            object.__setattr__(self, "matching_fallback_confidence", floor)
        if self.dilation_radius < 0:
            raise ValueError("dilation_radius must be non-negative")
        if self.reference_policy not in {
            "cog4d_quality",
            "cog4d_stable",
            "cog4d_silhouette",
            "cog4d_silhouette_fallback",
            "sam4d_compat",
        }:
            raise ValueError(
                "reference_policy must be cog4d_quality, cog4d_stable, "
                "cog4d_silhouette, cog4d_silhouette_fallback or sam4d_compat"
            )
        for name in (
            "min_support",
            "min_track_frames",
            "min_consecutive_frames",
            "min_mesh_vertices",
            "min_mesh_faces",
        ):
            if cast(int, getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.min_consecutive_frames > self.min_track_frames:
            raise ValueError("min_consecutive_frames cannot exceed min_track_frames")

    @property
    def geometry_backend(self) -> str:
        return self.backends.geometry

    @property
    def tracking_backend(self) -> str:
        return self.backends.tracking

    @property
    def completion_backend(self) -> str:
        return self.backends.completion


@dataclass(frozen=True, slots=True)
class BackendConfig:
    """External asset identity without importing or resolving the backend."""

    name: str
    kind: str
    source_root: str | None = None
    source_commit: str | None = None
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    device: str = "cuda"
    dtype: str = "float32"
    options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty(self.name, "backend.name")
        _require_nonempty(self.kind, "backend.kind")
        if self.kind not in {"geometry", "tracking", "completion", "matching"}:
            raise ValueError(
                "backend.kind must be geometry, tracking, completion, or matching"
            )
        _require_nonempty(self.device, "backend.device")
        _require_nonempty(self.dtype, "backend.dtype")
        for name in (
            "source_root",
            "source_commit",
            "checkpoint_path",
            "checkpoint_sha256",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_nonempty(value, f"backend.{name}")
        if self.checkpoint_sha256 is not None:
            digest = self.checkpoint_sha256.lower()
            if len(digest) != 64 or any(
                char not in "0123456789abcdef" for char in digest
            ):
                raise ValueError("checkpoint_sha256 must be a 64-character hex digest")
            object.__setattr__(self, "checkpoint_sha256", digest)
        if not isinstance(self.options, Mapping):
            raise TypeError("backend.options must be a mapping")
        object.__setattr__(self, "options", _freeze_mapping(self.options))


@dataclass(frozen=True, slots=True)
class Cog4DConfig:
    """Fully composed V1 configuration."""

    pipeline: PipelineConfig
    geometry: BackendConfig
    tracking: BackendConfig
    completion: BackendConfig

    def __post_init__(self) -> None:
        if not all(
            isinstance(backend, BackendConfig)
            for backend in (self.geometry, self.tracking, self.completion)
        ) or not isinstance(self.pipeline, PipelineConfig):
            raise TypeError("Cog4DConfig sections must be validated config objects")
        expected = {
            "geometry": self.geometry,
            "tracking": self.tracking,
            "completion": self.completion,
        }
        for kind, backend in expected.items():
            if backend.kind != kind:
                raise ValueError(
                    f"{kind} config declares backend kind {backend.kind!r}"
                )
            selected = getattr(self.pipeline.backends, kind)
            if backend.name != selected:
                raise ValueError(
                    f"pipeline selects {selected!r} for {kind}, "
                    f"but composed backend is {backend.name!r}"
                )


def _construct(cls: type[_T], data: Mapping[str, object]) -> _T:
    allowed = {item.name for item in fields(cls) if item.init}  # type: ignore[arg-type]
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {', '.join(unknown)}")
    return cls(**dict(data))


def pipeline_config_from_mapping(data: Mapping[str, object]) -> PipelineConfig:
    """Build a validated frozen pipeline config from Hydra-like mappings."""

    values = dict(data)
    backend_values = values.get("backends", {})
    if isinstance(backend_values, BackendSelection):
        selection = backend_values
    elif isinstance(backend_values, Mapping):
        selection = _construct(BackendSelection, backend_values)
    else:
        raise TypeError("pipeline.backends must be a mapping")
    values["backends"] = selection
    return _construct(PipelineConfig, values)


def backend_config_from_mapping(data: Mapping[str, object]) -> BackendConfig:
    """Build one backend asset configuration without touching its paths."""

    return _construct(BackendConfig, data)


def cog4d_config_from_mapping(data: Mapping[str, object]) -> Cog4DConfig:
    """Build a validated configuration from an OmegaConf-compatible mapping."""

    required = {"pipeline", "geometry", "tracking", "completion"}
    missing = sorted(required - set(data))
    unknown = sorted(set(data) - required)
    if missing or unknown:
        raise ValueError(f"config fields missing={missing}, unknown={unknown}")
    nested = {key: data[key] for key in required}
    if not all(isinstance(value, Mapping) for value in nested.values()):
        raise TypeError("all composed configuration sections must be mappings")
    return Cog4DConfig(
        pipeline=pipeline_config_from_mapping(
            cast(Mapping[str, object], nested["pipeline"])
        ),
        geometry=backend_config_from_mapping(
            cast(Mapping[str, object], nested["geometry"])
        ),
        tracking=backend_config_from_mapping(
            cast(Mapping[str, object], nested["tracking"])
        ),
        completion=backend_config_from_mapping(
            cast(Mapping[str, object], nested["completion"])
        ),
    )


def _plain(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        result = {
            item.name: _plain(getattr(value, item.name)) for item in fields(value)
        }
        # Keep the configuration hashes of pre-recovery runs reproducible.
        if isinstance(value, PipelineConfig):
            if value.matching_fallback_confidence is None:
                result.pop("matching_fallback_confidence")
            if not value.retry_failed_matching:
                result.pop("retry_failed_matching")
            if not value.coherent_depth_retry:
                result.pop("coherent_depth_retry")
            if not value.reference_fallback:
                result.pop("reference_fallback")
            if not value.fixed_camera_background:
                result.pop("fixed_camera_background")
            if value.background_fusion is None:
                result.pop("background_fusion")
            if value.fusion_min_confidence is None:
                result.pop("fusion_min_confidence")
        return result
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    return value


def config_hash(config: object) -> str:
    """Return a deterministic SHA-256 over semantic configuration values."""

    if not is_dataclass(config) or isinstance(config, type):
        raise TypeError("config_hash requires a dataclass configuration object")

    encoded = json.dumps(
        _plain(config), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def default_config_dir() -> Path:
    """Locate checked-in configs in a source tree or an installed wheel."""

    package_root = Path(__file__).resolve().parent.parent
    source_tree = package_root.parent / "configs"
    if package_root.name == "src" and source_tree.is_dir():
        return source_tree
    # pip --target installs data files beside the package, outside sys.prefix.
    target = package_root / "share" / "cog4d" / "configs"
    if target.is_dir():
        return target
    installed = Path(sysconfig.get_path("data")) / "share" / "cog4d" / "configs"
    if installed.is_dir():
        return installed
    raise FileNotFoundError("COG4D Hydra configuration directory is unavailable")
