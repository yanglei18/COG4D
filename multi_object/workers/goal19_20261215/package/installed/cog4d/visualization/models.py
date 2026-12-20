"""Immutable records for deterministic post-hoc visualization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

VisualizationStage = Literal["all", "scene", "decomposition", "correspondence"]


@dataclass(frozen=True, slots=True)
class VisualizationCounts:
    decomposition_frames: int = 0
    completion_tracks: int = 0
    correspondence_frames: int = 0
    correspondence_candidates: int = 0
    grounding_tracks: int = 0
    grounding_observations: int = 0
    scene_frames: int = 0
    images: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "decomposition_frames": self.decomposition_frames,
            "completion_tracks": self.completion_tracks,
            "correspondence_frames": self.correspondence_frames,
            "correspondence_candidates": self.correspondence_candidates,
            "grounding_tracks": self.grounding_tracks,
            "grounding_observations": self.grounding_observations,
            "scene_frames": self.scene_frames,
            "images": self.images,
        }


@dataclass(frozen=True, slots=True)
class ImageRecord:
    kind: str
    path: str
    sha256: str
    byte_count: int
    width: int
    height: int
    frame_id: str | None = None
    track_uid: str | None = None
    candidate_index: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "path": self.path,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "width": self.width,
            "height": self.height,
            "frame_id": self.frame_id,
            "track_uid": self.track_uid,
            "candidate_index": self.candidate_index,
        }


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    track_uid: str
    frame_id: str
    frame_index: int
    candidate_index: int
    raw_match_count: int
    lifted_support_count: int
    mean_confidence: float
    selected: bool | None
    pair_match_sha256: str
    hypothesis_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "track_uid": self.track_uid,
            "frame_id": self.frame_id,
            "frame_index": self.frame_index,
            "candidate_index": self.candidate_index,
            "raw_match_count": self.raw_match_count,
            "lifted_support_count": self.lifted_support_count,
            "mean_confidence": self.mean_confidence,
            "selected": self.selected,
            "pair_match_sha256": self.pair_match_sha256,
            "hypothesis_sha256": self.hypothesis_sha256,
        }


@dataclass(frozen=True, slots=True)
class CompletionRecord:
    track_uid: str
    reference_frame_id: str
    vertex_count: int
    face_count: int
    mesh_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "track_uid": self.track_uid,
            "reference_frame_id": self.reference_frame_id,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "mesh_sha256": self.mesh_sha256,
        }


@dataclass(frozen=True, slots=True)
class GroundingRecord:
    track_uid: str
    shared_scale: float
    observation_count: int
    selected_candidate_indices: tuple[int, ...]
    converged: bool
    iterations: int
    objective_history: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "track_uid": self.track_uid,
            "shared_scale": self.shared_scale,
            "observation_count": self.observation_count,
            "selected_candidate_indices": list(self.selected_candidate_indices),
            "converged": self.converged,
            "iterations": self.iterations,
            "objective_history": list(self.objective_history),
        }


@dataclass(frozen=True, slots=True)
class SceneFrameRecord:
    frame_id: str
    frame_index: int
    point_count: int
    point_cloud_sha256: str
    representation: Literal["layered", "materialized"] = "materialized"
    source_geometry_sha256s: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_id": self.frame_id,
            "frame_index": self.frame_index,
            "point_count": self.point_count,
            "point_cloud_sha256": self.point_cloud_sha256,
            "representation": self.representation,
            "source_geometry_sha256s": list(self.source_geometry_sha256s),
        }


@dataclass(frozen=True, slots=True)
class VisualizationResult:
    output_root: Path
    status: str
    counts: VisualizationCounts
    report_path: Path


@dataclass(frozen=True, slots=True)
class SceneVideoResult:
    output_path: Path
    sidecar_path: Path
    frame_count: int
    fps: float
    codec: str
    pixel_format: str
    width: int
    height: int
    duration_seconds: float
    sha256: str
    byte_count: int
    source_report_sha256: str
