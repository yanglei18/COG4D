"""Fail-closed ffprobe verification for exported scene videos."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from cog4d.visualization.video_source import SceneVideoExportError


@dataclass(frozen=True, slots=True)
class VideoProbe:
    pixel_format: str
    duration_seconds: float


def _integer(value: object, *, label: str) -> int:
    if isinstance(value, bool):
        raise SceneVideoExportError(f"ffprobe {label} is not an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    raise SceneVideoExportError(f"ffprobe {label} is not an integer")


def _optional_integer(value: object, *, label: str) -> int | None:
    if value is None or value == "N/A":
        return None
    return _integer(value, label=label)


def _positive_float(value: object, *, label: str) -> float:
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        raise SceneVideoExportError(f"ffprobe {label} is not numeric")
    try:
        number = float(value)
    except ValueError as error:
        raise SceneVideoExportError(f"ffprobe {label} is not numeric") from error
    if not math.isfinite(number) or number <= 0.0:
        raise SceneVideoExportError(f"ffprobe {label} is not finite and positive")
    return number


def _rate(value: object, *, label: str) -> float:
    if not isinstance(value, str) or not value:
        raise SceneVideoExportError(f"ffprobe {label} is not a frame rate")
    try:
        rate = float(Fraction(value))
    except (ValueError, ZeroDivisionError) as error:
        raise SceneVideoExportError(f"ffprobe {label} is not a frame rate") from error
    if not math.isfinite(rate) or rate <= 0.0:
        raise SceneVideoExportError(f"ffprobe {label} is not a positive frame rate")
    return rate


def probe_video(
    *,
    video: Path,
    ffprobe_bin: str | Path,
    frame_count: int,
    fps: float,
    width: int,
    height: int,
    codec: str,
    pixel_format: str,
) -> VideoProbe:
    """Verify encoded media properties before either destination is published."""

    executable = str(ffprobe_bin).strip()
    if not executable:
        raise SceneVideoExportError("ffprobe_bin must not be empty")
    command = [
        executable,
        "-v",
        "error",
        "-count_frames",
        "-show_entries",
        (
            "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,"
            "r_frame_rate,nb_frames,nb_read_frames,duration:format=duration"
        ),
        "-of",
        "json",
        str(video),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise SceneVideoExportError(f"failed to launch ffprobe: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "no stderr"
        raise SceneVideoExportError(
            f"ffprobe failed with exit code {completed.returncode}: {detail}"
        )
    try:
        payload = json.loads(completed.stdout)
    except (TypeError, ValueError) as error:
        raise SceneVideoExportError(
            f"ffprobe returned invalid JSON: {error}"
        ) from error
    if not isinstance(payload, Mapping):
        raise SceneVideoExportError("ffprobe result is not a JSON object")
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise SceneVideoExportError("ffprobe result has no stream list")
    video_streams = [
        stream
        for stream in streams
        if isinstance(stream, Mapping) and stream.get("codec_type") == "video"
    ]
    if len(video_streams) != 1:
        raise SceneVideoExportError("ffprobe must report exactly one video stream")
    stream = video_streams[0]
    if stream.get("codec_name") != codec:
        raise SceneVideoExportError(f"ffprobe codec is not {codec}")
    if stream.get("pix_fmt") != pixel_format:
        raise SceneVideoExportError(
            f"ffprobe pixel format is not {pixel_format}"
        )
    if (
        _integer(stream.get("width"), label="width") != width
        or _integer(stream.get("height"), label="height") != height
    ):
        raise SceneVideoExportError("ffprobe video dimensions do not match the frames")
    counted = _integer(stream.get("nb_read_frames"), label="frame count")
    declared = _optional_integer(
        stream.get("nb_frames"), label="declared frame count"
    )
    if counted != frame_count or (
        declared is not None and declared != frame_count
    ):
        raise SceneVideoExportError("ffprobe frame count does not match the input")
    for key in ("avg_frame_rate", "r_frame_rate"):
        actual_fps = _rate(stream.get(key), label=key)
        if not math.isclose(actual_fps, fps, rel_tol=1e-7, abs_tol=1e-7):
            raise SceneVideoExportError(
                "ffprobe frame rate does not match requested fps"
            )
    expected_duration = frame_count / fps
    format_record = payload.get("format")
    if not isinstance(format_record, Mapping):
        raise SceneVideoExportError("ffprobe result has no format record")
    format_duration = _positive_float(
        format_record.get("duration"), label="format duration"
    )
    raw_stream_duration = stream.get("duration")
    stream_duration = (
        None
        if raw_stream_duration is None or raw_stream_duration == "N/A"
        else _positive_float(raw_stream_duration, label="stream duration")
    )
    tolerance = max(1e-3, expected_duration * 1e-4)
    if any(
        not math.isclose(value, expected_duration, rel_tol=0.0, abs_tol=tolerance)
        for value in (format_duration, stream_duration)
        if value is not None
    ):
        raise SceneVideoExportError("ffprobe duration does not match fixed-rate timing")
    return VideoProbe(pixel_format=pixel_format, duration_seconds=format_duration)
