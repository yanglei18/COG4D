"""Atomic H.264 export from verified scene-composition frames."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.visualization.models import SceneVideoResult
from cog4d.visualization.video_probe import probe_video
from cog4d.visualization.video_source import (
    SceneVideoExportError,
    VideoFrameInput,
    lexical_absolute,
    load_video_source,
    reject_symlink_components,
    validated_fps,
)

_VIDEO_SCHEMA = "cog4d_scene_video_v1"
_CODEC = "h264"
_ENCODER = "libx264"
_PIXEL_FORMAT = "yuv420p"

__all__ = ["SceneVideoExportError", "export_scene_video"]


class _PublishRecoveryError(SceneVideoExportError):
    def __init__(self, staging: Path) -> None:
        self.recovery_staging = staging
        super().__init__(
            "failed to restore video destinations; "
            f"recovery staging preserved at: {staging}"
        )


def _prepare_output(
    root: Path,
    output_path: Path | None,
    *,
    overwrite: bool,
) -> tuple[Path, Path]:
    default = root / "scene_composition" / "scene_composition.mp4"
    output = lexical_absolute(output_path or default)
    if output.suffix.lower() != ".mp4":
        raise SceneVideoExportError(f"video output must use the .mp4 suffix: {output}")
    sidecar = Path(f"{output}.json")
    reject_symlink_components(output, label="video output")
    reject_symlink_components(sidecar, label="video sidecar")
    output.parent.mkdir(parents=True, exist_ok=True)
    reject_symlink_components(output, label="video output")
    for path in (output, sidecar):
        if path.exists() and not path.is_file():
            raise SceneVideoExportError(f"video destination is not a file: {path}")
        if not overwrite and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"video destination already exists: {path}")
    return output, sidecar


def _run_ffmpeg(
    *,
    frames: tuple[VideoFrameInput, ...],
    staging: Path,
    fps: float,
    ffmpeg_bin: str | Path,
) -> Path:
    executable = str(ffmpeg_bin).strip()
    if not executable:
        raise SceneVideoExportError("ffmpeg_bin must not be empty")
    for position, frame in enumerate(frames):
        copied = staging / f"frame_{position:08d}.png"
        shutil.copyfile(frame.path, copied)
        if sha256_file(copied) != frame.sha256:
            raise SceneVideoExportError(
                f"scene frame changed during export: {frame.relative_path}"
            )
    output = staging / "scene_composition.mp4"
    fps_text = format(fps, ".12g")
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-framerate",
        fps_text,
        "-start_number",
        "0",
        "-i",
        str(staging / "frame_%08d.png"),
        "-frames:v",
        str(len(frames)),
        "-an",
        "-c:v",
        _ENCODER,
        "-pix_fmt",
        _PIXEL_FORMAT,
        "-r",
        fps_text,
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise SceneVideoExportError(f"failed to launch ffmpeg: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "no stderr"
        raise SceneVideoExportError(
            f"ffmpeg failed with exit code {completed.returncode}: {detail}"
        )
    if output.is_symlink() or not output.is_file() or output.stat().st_size <= 0:
        raise SceneVideoExportError("ffmpeg did not produce a regular non-empty MP4")
    return output


def _publish_link(source: Path, target: Path) -> None:
    os.link(source, target, follow_symlinks=False)


def _publish_replace(source: Path, target: Path) -> None:
    source.replace(target)


def _restore_backup(source: Path, target: Path) -> None:
    os.replace(source, target)


def _publish(
    staged_video: Path,
    staged_sidecar: Path,
    output: Path,
    sidecar: Path,
    *,
    overwrite: bool,
) -> None:
    reject_symlink_components(output, label="video output")
    reject_symlink_components(sidecar, label="video sidecar")
    for target in (output, sidecar):
        if target.exists() and not target.is_file():
            raise SceneVideoExportError(
                f"video destination is not a regular file: {target}"
            )
    if not overwrite:
        try:
            for source, target in (
                (staged_video, output),
                (staged_sidecar, sidecar),
            ):
                _publish_link(source, target)
        except BaseException:
            for source, target in (
                (staged_video, output),
                (staged_sidecar, sidecar),
            ):
                if target.is_file() and os.path.samefile(source, target):
                    target.unlink(missing_ok=True)
            raise
        return

    targets = (output, sidecar)
    staged = (staged_video, staged_sidecar)
    existed = tuple(target.exists() for target in targets)
    backups = tuple(
        staged_video.parent / f"previous_{index}" for index in range(len(targets))
    )
    try:
        for target, backup, was_present in zip(targets, backups, existed, strict=True):
            if was_present:
                _publish_replace(target, backup)
        for source, target in zip(staged, targets, strict=True):
            _publish_replace(source, target)
    except BaseException:
        rollback_errors: list[BaseException] = []
        for target, backup, was_present in reversed(
            tuple(zip(targets, backups, existed, strict=True))
        ):
            try:
                if backup.exists():
                    target.unlink(missing_ok=True)
                    _restore_backup(backup, target)
                elif not was_present:
                    target.unlink(missing_ok=True)
            except BaseException as error:
                rollback_errors.append(error)
        if rollback_errors:
            raise _PublishRecoveryError(staged_video.parent) from rollback_errors[0]
        raise


def export_scene_video(
    visualization_root: Path,
    *,
    output_path: Path | None = None,
    fps: float = 4.0,
    ffmpeg_bin: str | Path = "ffmpeg",
    ffprobe_bin: str | Path = "ffprobe",
    overwrite: bool = False,
) -> SceneVideoResult:
    """Export verified scene-composition PNGs in frame-index order to H.264."""

    root, report_path, report_sha256, frames = load_video_source(visualization_root)
    fixed_fps = validated_fps(fps)
    output, sidecar = _prepare_output(root, output_path, overwrite=overwrite)
    if report_path in {output, sidecar} or any(
        frame.path in {output, sidecar} for frame in frames
    ):
        raise SceneVideoExportError("video destinations overlap source artifacts")

    staging = Path(tempfile.mkdtemp(prefix=".cog4d-video-", dir=output.parent))
    cleanup_staging = True
    try:
        staged_video = _run_ffmpeg(
            frames=frames,
            staging=staging,
            fps=fixed_fps,
            ffmpeg_bin=ffmpeg_bin,
        )
        width, height = frames[0].width, frames[0].height
        probe = probe_video(
            video=staged_video,
            ffprobe_bin=ffprobe_bin,
            frame_count=len(frames),
            fps=fixed_fps,
            width=width,
            height=height,
            codec=_CODEC,
            pixel_format=_PIXEL_FORMAT,
        )
        video_sha256 = sha256_file(staged_video)
        video_bytes = staged_video.stat().st_size
        staged_sidecar = staging / "scene_composition.mp4.json"
        atomic_write_json(
            staged_sidecar,
            {
                "schema_version": _VIDEO_SCHEMA,
                "status": "success",
                "path_base": "visualization_root",
                "source_report": {
                    "path": "visualization_report.json",
                    "sha256": report_sha256,
                },
                "frame_count": len(frames),
                "frames": [frame.to_dict() for frame in frames],
                "fps": fixed_fps,
                "timing_mode": "fixed_playback_fps",
                "codec": _CODEC,
                "encoder": _ENCODER,
                "pixel_format": probe.pixel_format,
                "width": width,
                "height": height,
                "duration_seconds": probe.duration_seconds,
                "video": {
                    "path": output.name,
                    "path_base": "sidecar_parent",
                    "sha256": video_sha256,
                    "byte_count": video_bytes,
                },
            },
        )
        _publish(
            staged_video,
            staged_sidecar,
            output,
            sidecar,
            overwrite=overwrite,
        )
    except _PublishRecoveryError:
        cleanup_staging = False
        raise
    finally:
        if cleanup_staging:
            shutil.rmtree(staging, ignore_errors=True)
    return SceneVideoResult(
        output_path=output,
        sidecar_path=sidecar,
        frame_count=len(frames),
        fps=fixed_fps,
        codec=_CODEC,
        pixel_format=probe.pixel_format,
        width=width,
        height=height,
        duration_seconds=probe.duration_seconds,
        sha256=video_sha256,
        byte_count=video_bytes,
        source_report_sha256=report_sha256,
    )
