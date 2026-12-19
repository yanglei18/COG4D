"""Decode sampled video frames into lossless pipeline inputs."""

import math
from importlib import import_module
from itertools import count
from pathlib import Path

from PIL import Image

from cog4d.input_prep import FrameInputSpec


def decode_video(
    video: Path,
    output_dir: Path,
    *,
    start_index: int = 0,
    frame_stride: int = 1,
    num_frames: int | None = None,
    input_fps: float | None = None,
) -> tuple[FrameInputSpec, ...]:
    """Sample in decode order, using the source index and constant-rate clock.

    input_fps overrides the stream FPS before sampling. Variable-rate presentation
    timestamps are not preserved. An explicit num_frames requires an exact window.
    """
    for name, value, minimum in (
        ("start_index", start_index, 0),
        ("frame_stride", frame_stride, 1),
        ("num_frames", num_frames if num_frames is not None else 1, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
    if input_fps is not None and (
        isinstance(input_fps, bool) or not isinstance(input_fps, (float, int))
    ):
        raise TypeError("input_fps must be a number")
    source = video.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"video is not a file: {source}")
    if not source.stat().st_size:
        raise ValueError(f"empty video: {source}")
    try:
        cv2 = import_module("cv2")
    except ImportError as error:
        raise RuntimeError("video input requires opencv-python-headless") from error

    destination = output_dir.expanduser().resolve()
    specs: list[FrameInputSpec] = []
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS) if input_fps is None else input_fps
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("video requires a finite positive FPS or valid input_fps")
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        destination.mkdir(parents=True, exist_ok=True)
        for index in count():
            ok, frame = capture.read()
            if not ok:
                if num_frames is not None:
                    raise ValueError(
                        f"requested {num_frames} frames but only {len(specs)} "
                        "are available after sampling"
                    )
                if math.isfinite(expected) and index < expected:
                    raise ValueError(
                        f"video ended at frame {index}, expected {expected}"
                    )
                break
            if frame is None or not frame.size:
                raise ValueError(f"empty video frame at index {index}")
            if index < start_index or (index - start_index) % frame_stride:
                continue
            frame_id = f"{index:05d}"
            path = destination / f"{frame_id}.png"
            with path.open("xb") as stream:
                specs.append(FrameInputSpec(path, frame_id, index / fps))
                Image.fromarray(frame[:, :, ::-1]).save(stream, format="PNG")
            if len(specs) == num_frames:
                break
        if not specs:
            raise ValueError("frame sampling selected no video frames")
        return tuple(specs)
    except BaseException:
        for spec in specs:
            spec.path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
