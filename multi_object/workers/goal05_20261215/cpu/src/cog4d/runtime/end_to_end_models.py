"""Immutable request and result models for the COG4D unified runner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

from cog4d.full_config import FullCog4DConfig
from cog4d.visualization.models import VisualizationStage


@dataclass(frozen=True, slots=True)
class EndToEndRequest:
    """Configuration for one fresh image-and-prompt experiment."""

    frames_dir: Path
    output_root: Path
    sequence_id: str
    config: FullCog4DConfig
    config_name: str
    config_dir: Path | None = None
    camera_id: str = "camera_0"
    frames_spec: Path | None = None
    input_fps: float | None = None
    start_index: int = 0
    frame_stride: int = 1
    num_frames: int | None = None
    queries_spec: Path | None = None
    seed_frame_id: str | None = None
    threshold: float = 0.5
    track_token: str | None = "object_0"
    text: str | None = None
    box: Sequence[float] | None = None
    point: Sequence[float] | None = None
    require_timestamps: bool = True
    allow_mock: bool = False
    min_grounded_observations: int = 3
    video_fps: float = 4.0
    max_matches: int = 200
    visualization_workers: int = 4
    visualization_stage: VisualizationStage = "all"
    defer_backend_asset_checks: bool = False
    ffmpeg_bin: str | Path = "ffmpeg"
    ffprobe_bin: str | Path = "ffprobe"

    def __post_init__(self) -> None:
        self._validate_identity_and_prompt()
        self._validate_sampling()
        if self.min_grounded_observations < 3:
            raise ValueError("min_grounded_observations must be at least 3")
        if self.video_fps <= 0.0:
            raise ValueError("video_fps must be positive")
        if self.max_matches < 1:
            raise ValueError("max_matches must be positive")
        if not 1 <= self.visualization_workers <= 8:
            raise ValueError("visualization_workers must be in [1, 8]")
        if self.visualization_stage not in {"all", "scene"}:
            raise ValueError("visualization_stage must be all or scene")
        if not isinstance(self.defer_backend_asset_checks, bool):
            raise TypeError("defer_backend_asset_checks must be boolean")

    def _validate_identity_and_prompt(self) -> None:
        if not self.sequence_id or self.sequence_id.strip() != self.sequence_id:
            raise ValueError("sequence_id must be a non-empty trimmed string")
        if not self.camera_id or self.camera_id.strip() != self.camera_id:
            raise ValueError("camera_id must be a non-empty trimmed string")
        prompt_count = sum(
            value is not None
            for value in (self.queries_spec, self.text, self.box, self.point)
        )
        if prompt_count != 1:
            raise ValueError(
                "exactly one prompt source is required: "
                "queries_spec, text, box, or point"
            )
        if self.text is not None and not self.text.strip():
            raise ValueError("text prompt must be non-empty")
        if not 0.0 <= float(self.threshold) <= 1.0:
            raise ValueError("threshold must be in [0, 1]")

    def _validate_sampling(self) -> None:
        if self.start_index < 0:
            raise ValueError("start_index must be non-negative")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be positive")
        if self.num_frames is not None and self.num_frames < 1:
            raise ValueError("num_frames must be positive")
        sampling = (
            self.start_index != 0
            or self.frame_stride != 1
            or self.num_frames is not None
        )
        if self.frames_spec is not None and (self.input_fps is not None or sampling):
            raise ValueError(
                "frames_spec cannot be combined with input_fps or directory sampling"
            )
        if self.input_fps is not None and self.input_fps <= 0.0:
            raise ValueError("input_fps must be positive")
        if (
            self.frames_spec is None
            and self.require_timestamps
            and self.input_fps is None
        ):
            raise ValueError(
                "input_fps is required unless frames_spec supplies timestamps; "
                "use allow-missing-timestamps only for an intentional exception"
            )


@dataclass(frozen=True, slots=True)
class EndToEndResult:
    """Terminal paths and conservative classification for a successful run."""

    output_root: Path
    run_root: Path
    visualization_root: Path
    video_path: Path
    report_path: Path
    timing_report_path: Path
    complete_path: Path
    sequence_id: str
    frame_count: int
    query_count: int
    classification: str
    status: str = "success"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "classification": self.classification,
            "sequence_id": self.sequence_id,
            "frame_count": self.frame_count,
            "query_count": self.query_count,
            "output_root": str(self.output_root),
            "run_root": str(self.run_root),
            "visualization_root": str(self.visualization_root),
            "video": str(self.video_path),
            "report": str(self.report_path),
            "timings": str(self.timing_report_path),
            "complete": str(self.complete_path),
        }


def plain_value(value: object) -> object:
    """Convert nested immutable configuration objects into JSON-safe values."""

    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: plain_value(getattr(value, item.name)) for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): plain_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [plain_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


__all__ = ["EndToEndRequest", "EndToEndResult", "plain_value"]
