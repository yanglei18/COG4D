"""Fail-closed loading of scene-composition video source frames."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from cog4d.io.artifacts import sha256_file

_REPORT_SCHEMA = "cog4d_visualization_v1"


class SceneVideoExportError(ValueError):
    """Raised when video inputs or the encoder result fail verification."""


@dataclass(frozen=True, slots=True)
class VideoFrameInput:
    frame_id: str
    frame_index: int
    relative_path: str
    path: Path
    sha256: str
    byte_count: int
    width: int
    height: int

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_id": self.frame_id,
            "frame_index": self.frame_index,
            "path": self.relative_path,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "width": self.width,
            "height": self.height,
        }


def lexical_absolute(path: Path) -> Path:
    return Path(os.path.abspath(path.expanduser()))


def reject_symlink_components(path: Path, *, label: str) -> None:
    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise SceneVideoExportError(
                f"{label} must not contain a symbolic-link component: {candidate}"
            )


def _visualization_root(path: Path) -> Path:
    root = lexical_absolute(path)
    reject_symlink_components(root, label="visualization root")
    if not root.is_dir():
        raise SceneVideoExportError(f"visualization root is not a directory: {root}")
    resolved = root.resolve(strict=True)
    if resolved != root:
        raise SceneVideoExportError(
            f"visualization root does not resolve lexically: {root}"
        )
    return root


def _root_file(root: Path, name: str) -> Path:
    if not name or Path(name).name != name:
        raise SceneVideoExportError(f"invalid root file name: {name}")
    path = root / name
    if path.is_symlink():
        raise SceneVideoExportError(f"root file must not be a symbolic link: {name}")
    if not path.is_file():
        raise SceneVideoExportError(f"missing root file: {name}")
    if path.resolve(strict=True) != path:
        raise SceneVideoExportError(f"root file does not resolve lexically: {name}")
    return path


def _declared_file(root: Path, value: object) -> tuple[str, Path]:
    if not isinstance(value, str) or not value:
        raise SceneVideoExportError("scene frame has no declared image path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise SceneVideoExportError(
            f"scene frame path escapes visualization root: {value}"
        )
    if relative.as_posix() != value:
        raise SceneVideoExportError(f"scene frame path is not lexical POSIX: {value}")
    path = root / relative
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise SceneVideoExportError(
                f"scene frame path must not contain a symbolic link: {value}"
            )
    if not path.is_file():
        raise SceneVideoExportError(f"missing scene frame image: {value}")
    resolved = path.resolve(strict=True)
    if resolved != path or root not in resolved.parents:
        raise SceneVideoExportError(
            f"scene frame path escapes visualization root: {value}"
        )
    return value, path


def _mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SceneVideoExportError(f"{label} must be a JSON object")
    return value


def _text(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise SceneVideoExportError(f"{label} must be a non-empty string")
    return value


def _integer(value: object, *, label: str, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SceneVideoExportError(f"{label} must be an integer")
    if value < (1 if positive else 0):
        raise SceneVideoExportError(f"{label} is out of range")
    return value


def _digest(value: object, *, label: str) -> str:
    digest = _text(value, label=label).lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise SceneVideoExportError(f"{label} is not a SHA-256 digest")
    return digest


def _load_frame_image(
    root: Path,
    frame_id: str,
    frame_index: int,
    raw_image: Mapping[str, Any],
) -> VideoFrameInput:
    relative_path, path = _declared_file(root, raw_image.get("path"))
    if path.suffix.lower() != ".png":
        raise SceneVideoExportError(f"scene frame is not a PNG: {relative_path}")
    declared_hash = _digest(raw_image.get("sha256"), label="scene frame sha256")
    declared_bytes = _integer(
        raw_image.get("byte_count"),
        label="scene frame byte_count",
        positive=True,
    )
    width = _integer(raw_image.get("width"), label="scene frame width", positive=True)
    height = _integer(
        raw_image.get("height"),
        label="scene frame height",
        positive=True,
    )
    if sha256_file(path) != declared_hash:
        raise SceneVideoExportError(f"scene frame hash mismatch: {relative_path}")
    if path.stat().st_size != declared_bytes:
        raise SceneVideoExportError(f"scene frame byte count mismatch: {relative_path}")
    try:
        with Image.open(path) as image:
            image.load()
            if image.format != "PNG":
                raise SceneVideoExportError(
                    f"scene frame is not encoded as PNG: {relative_path}"
                )
            actual_size = image.size
    except (OSError, UnidentifiedImageError) as error:
        raise SceneVideoExportError(
            f"invalid scene frame image {relative_path}: {error}"
        ) from error
    if actual_size != (width, height):
        raise SceneVideoExportError(
            f"scene frame dimensions mismatch: {relative_path}"
        )
    return VideoFrameInput(
        frame_id=frame_id,
        frame_index=frame_index,
        relative_path=relative_path,
        path=path,
        sha256=declared_hash,
        byte_count=declared_bytes,
        width=width,
        height=height,
    )


def _load_frames(root: Path, report: Mapping[str, Any]) -> tuple[VideoFrameInput, ...]:
    if report.get("schema_version") != _REPORT_SCHEMA:
        raise SceneVideoExportError("unsupported visualization report schema")
    if report.get("status") != "success":
        raise SceneVideoExportError("visualization report is not successful")
    raw_scenes = report.get("scene_composition_frames")
    raw_images = report.get("images")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise SceneVideoExportError(
            "visualization report has no scene-composition frames"
        )
    if not isinstance(raw_images, list):
        raise SceneVideoExportError("visualization report has no image records")

    images_by_frame: dict[str, Mapping[str, Any]] = {}
    for raw in raw_images:
        image = _mapping(raw, label="image record")
        if image.get("kind") != "object_complete_scene_frame":
            continue
        frame_id = _text(image.get("frame_id"), label="image frame_id")
        if frame_id in images_by_frame:
            raise SceneVideoExportError("image frame_ids are not unique")
        images_by_frame[frame_id] = image

    identities: list[tuple[int, str]] = []
    for raw in raw_scenes:
        scene = _mapping(raw, label="scene frame record")
        frame_id = _text(scene.get("frame_id"), label="scene frame_id")
        frame_index = _integer(scene.get("frame_index"), label="scene frame_index")
        identities.append((frame_index, frame_id))
    if len({item[0] for item in identities}) != len(identities):
        raise SceneVideoExportError("scene frame indices are not unique")
    scene_frame_ids = {item[1] for item in identities}
    if len(scene_frame_ids) != len(identities):
        raise SceneVideoExportError("scene frame_ids are not unique")
    image_frame_ids = set(images_by_frame)
    if scene_frame_ids != image_frame_ids:
        missing = sorted(scene_frame_ids - image_frame_ids)
        extra = sorted(image_frame_ids - scene_frame_ids)
        raise SceneVideoExportError(
            "scene/image frame-id sets differ "
            f"(missing={missing}, extra={extra})"
        )
    declared_paths = [
        _text(image.get("path"), label="scene frame image path")
        for image in images_by_frame.values()
    ]
    if len(set(declared_paths)) != len(declared_paths):
        raise SceneVideoExportError("scene frame source paths are not unique")

    frames: list[VideoFrameInput] = []
    for frame_index, frame_id in sorted(identities):
        frames.append(
            _load_frame_image(root, frame_id, frame_index, images_by_frame[frame_id])
        )
    source_paths = [frame.relative_path for frame in frames]
    if len(set(source_paths)) != len(source_paths):
        raise SceneVideoExportError("scene frame source paths are not unique")
    sizes = {(frame.width, frame.height) for frame in frames}
    if len(sizes) != 1:
        raise SceneVideoExportError("scene frame dimensions are inconsistent")
    width, height = next(iter(sizes))
    if width % 2 or height % 2:
        raise SceneVideoExportError("H.264 yuv420p requires even frame dimensions")
    return tuple(frames)


def load_video_source(
    visualization_root: Path,
) -> tuple[Path, Path, str, tuple[VideoFrameInput, ...]]:
    root = _visualization_root(visualization_root)
    report_path = _root_file(root, "visualization_report.json")
    try:
        report_bytes = report_path.read_bytes()
        report_sha256 = hashlib.sha256(report_bytes).hexdigest()
        report = json.loads(report_bytes)
    except (OSError, TypeError, ValueError) as error:
        raise SceneVideoExportError(f"invalid visualization report: {error}") from error
    if not isinstance(report, Mapping):
        raise SceneVideoExportError("visualization report must be a JSON object")
    return root, report_path, report_sha256, _load_frames(root, report)


def validated_fps(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneVideoExportError("fps must be a finite positive number")
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0.0:
        raise SceneVideoExportError("fps must be a finite positive number")
    return fps
