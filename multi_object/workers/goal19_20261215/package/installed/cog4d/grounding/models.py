"""Immutable in-memory values used by the grounding optimizer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import PairMatchRequest


def _points(value: NDArray[np.floating], name: str) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=np.float64).copy()
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 3:
        raise ValueError(f"{name} must have shape [N, 3] with N >= 3")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    result.setflags(write=False)
    return result


def _weights(value: NDArray[np.floating], count: int) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=np.float64).reshape(-1).copy()
    if result.shape != (count,):
        raise ValueError("weights must contain one value per correspondence")
    if not np.isfinite(result).all() or np.any(result < 0.0):
        raise ValueError("weights must be finite and non-negative")
    if float(np.sum(result)) <= 0.0:
        raise ValueError("at least one correspondence weight must be positive")
    result.setflags(write=False)
    return result


def _rotation(value: NDArray[np.floating]) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != (3, 3) or not np.isfinite(result).all():
        raise ValueError("rotation must be a finite 3x3 matrix")
    if not np.allclose(result.T @ result, np.eye(3), atol=1e-5, rtol=0.0):
        raise ValueError("rotation must be orthonormal")
    if not np.isclose(np.linalg.det(result), 1.0, atol=1e-5, rtol=0.0):
        raise ValueError("rotation must have determinant +1")
    result.setflags(write=False)
    return result


def _translation(value: NDArray[np.floating]) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=np.float64).reshape(-1).copy()
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("translation must be a finite three-vector")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class HypothesisData:
    """One candidate view containing many canonical-to-scene 3D pairs."""

    sequence_id: str
    track_uid: str
    frame_id: str
    frame_index: int
    candidate_index: int
    canonical_points: NDArray[np.float64]
    scene_points: NDArray[np.float64]
    weights: NDArray[np.float64]
    hypothesis_sha256: str
    timestamp_seconds: float
    observation_confidence: float = 1.0
    render_request: PairMatchRequest | None = None

    def __post_init__(self) -> None:
        if not self.sequence_id or not self.track_uid or not self.frame_id:
            raise ValueError("hypothesis identity fields must be non-empty")
        if self.frame_index < 0 or self.candidate_index < 0:
            raise ValueError("frame and candidate indices must be non-negative")
        timestamp = float(self.timestamp_seconds)
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("timestamp_seconds must be finite and non-negative")
        confidence = float(self.observation_confidence)
        if not np.isfinite(confidence) or not 0.0 < confidence <= 1.0:
            raise ValueError("observation_confidence must lie in (0, 1]")
        if len(self.hypothesis_sha256) != 64:
            raise ValueError("hypothesis_sha256 must contain 64 hex characters")
        try:
            int(self.hypothesis_sha256, 16)
        except ValueError as error:
            raise ValueError("hypothesis_sha256 must be hexadecimal") from error
        canonical = _points(self.canonical_points, "canonical_points")
        scene = _points(self.scene_points, "scene_points")
        if canonical.shape != scene.shape:
            raise ValueError("canonical and scene point arrays must have equal shape")
        object.__setattr__(self, "canonical_points", canonical)
        object.__setattr__(self, "scene_points", scene)
        object.__setattr__(self, "weights", _weights(self.weights, len(canonical)))
        object.__setattr__(self, "timestamp_seconds", timestamp)
        object.__setattr__(self, "observation_confidence", confidence)


@dataclass(frozen=True, slots=True)
class PoseState:
    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rotation", _rotation(self.rotation))
        object.__setattr__(self, "translation", _translation(self.translation))


@dataclass(frozen=True, slots=True)
class GroundingObservationSolution:
    frame_id: str
    frame_index: int
    timestamp_seconds: float
    selected_candidate_index: int
    pose: PoseState
    support_count: int
    inlier_count: int
    residual: float
    confidence: float
    hypothesis_sha256: str
    scale: float | None = None


@dataclass(frozen=True, slots=True)
class TrackGroundingSolution:
    sequence_id: str
    track_uid: str
    shared_scale: float
    observations: tuple[GroundingObservationSolution, ...]
    objective_history: tuple[float, ...]
    iterations: int
    converged: bool
    scale_mode: str = "shared"

    def __post_init__(self) -> None:
        if self.scale_mode not in {"shared", "per_observation"}:
            raise ValueError("invalid scale_mode")
        if self.scale_mode == "per_observation" and any(
            item.scale is None or not np.isfinite(item.scale) or item.scale <= 0
            for item in self.observations
        ):
            raise ValueError(
                "per_observation scale requires positive observation scales"
            )
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(self, "objective_history", tuple(self.objective_history))
        if self.shared_scale <= 0.0 or not np.isfinite(self.shared_scale):
            raise ValueError("shared_scale must be finite and positive")
        if not self.observations:
            raise ValueError("grounding solution requires observations")
        indices = tuple(item.frame_index for item in self.observations)
        if indices != tuple(sorted(indices)) or len(indices) != len(set(indices)):
            raise ValueError("grounding observations must have unique sorted frames")
        timestamps = tuple(item.timestamp_seconds for item in self.observations)
        if any(
            second <= first
            for first, second in zip(timestamps, timestamps[1:], strict=False)
        ):
            raise ValueError("grounding observation timestamps must increase")
        if self.iterations < 1 or self.iterations != len(self.objective_history):
            raise ValueError("iterations must match non-empty objective_history")
        if not isinstance(self.converged, bool):
            raise TypeError("converged must be boolean")
        if any(
            not np.isfinite(value) or value < 0.0 for value in self.objective_history
        ):
            raise ValueError("objective_history must be finite and non-negative")
