"""Typed server-run profiles for path-free COG4D launch commands."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cog4d.config import default_config_dir
from cog4d.full_config import FullCog4DConfig
from cog4d.runtime.end_to_end_models import EndToEndRequest
from cog4d.visualization.models import VisualizationStage

_PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _nonempty(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _number(value: object, label: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _integer(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    return value


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a boolean")
    return value


def _optional_sequence(
    value: object,
    *,
    label: str,
    length: int,
) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise TypeError(f"{label} must be a sequence")
    result = tuple(float(item) for item in value)
    if len(result) != length:
        raise ValueError(f"{label} must contain {length} values")
    return result


@dataclass(frozen=True, slots=True)
class ServerPrompt:
    """One fully configured prompt for a server run."""

    kind: str
    value: str | tuple[float, ...]
    threshold: float = 0.5
    track_token: str | None = "object_0"

    def __post_init__(self) -> None:
        if self.kind not in {"text", "box", "point"}:
            raise ValueError("prompt.kind must be text, box, or point")
        if not 0.0 <= float(self.threshold) <= 1.0:
            raise ValueError("prompt.threshold must be in [0, 1]")
        if self.kind == "text":
            _nonempty(self.value, "prompt.value")
            return
        expected = 4 if self.kind == "box" else 2
        values = _optional_sequence(
            self.value,
            label="prompt.value",
            length=expected,
        )
        if values is None:
            raise ValueError("prompt.value is required")
        object.__setattr__(self, "value", values)


@dataclass(frozen=True, slots=True)
class ServerRunProfile:
    """All inputs and runtime controls needed for one server experiment."""

    profile_name: str
    method_config: str
    frames_dir: Path
    output_base: Path
    output_name: str
    sequence_id: str
    camera_id: str
    prompt: ServerPrompt
    input_fps: float
    start_index: int = 0
    frame_stride: int = 1
    num_frames: int | None = None
    video_fps: float = 4.0
    max_matches: int = 200
    visualization_workers: int = 4
    visualization_stage: VisualizationStage = "scene"
    require_timestamps: bool = True
    allow_mock: bool = False
    min_grounded_observations: int = 3
    defer_backend_asset_checks: bool = False
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    def __post_init__(self) -> None:
        for value, label in (
            (self.profile_name, "profile_name"),
            (self.method_config, "method_config"),
            (self.output_name, "output_name"),
            (self.sequence_id, "sequence_id"),
            (self.camera_id, "camera_id"),
        ):
            _nonempty(value, label)
        if self.input_fps <= 0.0 or self.video_fps <= 0.0:
            raise ValueError("input_fps and video_fps must be positive")
        if self.start_index < 0 or self.frame_stride < 1:
            raise ValueError("invalid frame sampling configuration")
        if self.num_frames is not None and self.num_frames < 1:
            raise ValueError("num_frames must be positive")
        if self.visualization_stage not in {"all", "scene"}:
            raise ValueError("visualization_stage must be all or scene")

    def output_root(self, *, now: datetime | None = None) -> Path:
        """Return a fresh timestamped output path under the configured base."""

        instant = now or datetime.now(UTC)
        suffix = instant.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        return self.output_base / f"{self.output_name}_{suffix}"

    def request(
        self,
        *,
        config: FullCog4DConfig,
        output_root: Path,
        config_dir: Path | None,
    ) -> EndToEndRequest:
        """Materialize the existing authoritative end-to-end request."""

        prompt = self.prompt
        return EndToEndRequest(
            frames_dir=self.frames_dir,
            output_root=output_root,
            sequence_id=self.sequence_id,
            config=config,
            config_name=self.method_config,
            config_dir=config_dir,
            camera_id=self.camera_id,
            input_fps=self.input_fps,
            start_index=self.start_index,
            frame_stride=self.frame_stride,
            num_frames=self.num_frames,
            threshold=prompt.threshold,
            track_token=prompt.track_token,
            text=cast(str, prompt.value) if prompt.kind == "text" else None,
            box=cast(tuple[float, ...], prompt.value) if prompt.kind == "box" else None,
            point=(
                cast(tuple[float, ...], prompt.value)
                if prompt.kind == "point"
                else None
            ),
            require_timestamps=self.require_timestamps,
            allow_mock=self.allow_mock,
            min_grounded_observations=self.min_grounded_observations,
            video_fps=self.video_fps,
            max_matches=self.max_matches,
            visualization_workers=self.visualization_workers,
            visualization_stage=self.visualization_stage,
            defer_backend_asset_checks=self.defer_backend_asset_checks,
            ffmpeg_bin=self.ffmpeg_bin,
            ffprobe_bin=self.ffprobe_bin,
        )


def _prompt_from_mapping(data: Mapping[str, object]) -> ServerPrompt:
    kind = _nonempty(data.get("kind"), "prompt.kind")
    value = data.get("value")
    if kind == "text":
        parsed: str | tuple[float, ...] = _nonempty(value, "prompt.value")
    else:
        expected = 4 if kind == "box" else 2
        parsed_values = _optional_sequence(
            value,
            label="prompt.value",
            length=expected,
        )
        if parsed_values is None:
            raise ValueError("prompt.value is required")
        parsed = parsed_values
    track_token_value = data.get("track_token", "object_0")
    track_token = (
        None
        if track_token_value is None
        else _nonempty(track_token_value, "prompt.track_token")
    )
    return ServerPrompt(
        kind=kind,
        value=parsed,
        threshold=_number(data.get("threshold", 0.5), "prompt.threshold"),
        track_token=track_token,
    )


def server_profile_from_mapping(data: Mapping[str, object]) -> ServerRunProfile:
    """Validate one resolved Hydra server-run mapping."""

    values = dict(data)
    values.pop("paths", None)
    prompt = values.pop("prompt", None)
    if not isinstance(prompt, Mapping):
        raise TypeError("server run prompt must be a mapping")
    values["prompt"] = _prompt_from_mapping(prompt)
    for name in ("frames_dir", "output_base"):
        values[name] = Path(_nonempty(values.get(name), name))
    allowed = set(ServerRunProfile.__dataclass_fields__)
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unknown server profile fields: {', '.join(unknown)}")
    num_frames_value = values.get("num_frames")
    num_frames = (
        None
        if num_frames_value is None
        else _integer(num_frames_value, "num_frames")
    )
    visualization_stage = _nonempty(
        values.get("visualization_stage", "scene"),
        "visualization_stage",
    )
    if visualization_stage not in {"all", "scene"}:
        raise ValueError("visualization_stage must be all or scene")
    return ServerRunProfile(
        profile_name=_nonempty(values.get("profile_name"), "profile_name"),
        method_config=_nonempty(values.get("method_config"), "method_config"),
        frames_dir=cast(Path, values["frames_dir"]),
        output_base=cast(Path, values["output_base"]),
        output_name=_nonempty(values.get("output_name"), "output_name"),
        sequence_id=_nonempty(values.get("sequence_id"), "sequence_id"),
        camera_id=_nonempty(values.get("camera_id"), "camera_id"),
        prompt=cast(ServerPrompt, values["prompt"]),
        input_fps=_number(values.get("input_fps"), "input_fps"),
        start_index=_integer(values.get("start_index", 0), "start_index"),
        frame_stride=_integer(values.get("frame_stride", 1), "frame_stride"),
        num_frames=num_frames,
        video_fps=_number(values.get("video_fps", 4.0), "video_fps"),
        max_matches=_integer(values.get("max_matches", 200), "max_matches"),
        visualization_workers=_integer(
            values.get("visualization_workers", 4),
            "visualization_workers",
        ),
        visualization_stage=cast(VisualizationStage, visualization_stage),
        require_timestamps=_boolean(
            values.get("require_timestamps", True),
            "require_timestamps",
        ),
        allow_mock=_boolean(values.get("allow_mock", False), "allow_mock"),
        min_grounded_observations=_integer(
            values.get("min_grounded_observations", 3),
            "min_grounded_observations",
        ),
        defer_backend_asset_checks=_boolean(
            values.get("defer_backend_asset_checks", False),
            "defer_backend_asset_checks",
        ),
        ffmpeg_bin=_nonempty(values.get("ffmpeg_bin", "ffmpeg"), "ffmpeg_bin"),
        ffprobe_bin=_nonempty(
            values.get("ffprobe_bin", "ffprobe"),
            "ffprobe_bin",
        ),
    )


def load_server_profile(
    name: str,
    *,
    config_dir: Path | None = None,
) -> ServerRunProfile:
    """Compose a named server-run profile without touching model assets."""

    if not _PROFILE_NAME.fullmatch(name):
        raise ValueError("server profile name contains unsupported characters")
    directory = (config_dir or default_config_dir()).resolve()
    with initialize_config_dir(version_base=None, config_dir=str(directory)):
        composed = compose(config_name=f"server_runs/{name}")
    container = OmegaConf.to_container(composed, resolve=True)
    if not isinstance(container, Mapping):
        raise TypeError("server profile root must be a mapping")
    return server_profile_from_mapping(cast(Mapping[str, object], container))


__all__ = [
    "ServerPrompt",
    "ServerRunProfile",
    "load_server_profile",
    "server_profile_from_mapping",
]
