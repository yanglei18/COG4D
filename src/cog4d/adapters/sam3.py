"""COG4D object queries over the SAM3 video predictor API."""

import shutil
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Row = dict[str, Any]


@contextmanager
def _frames(files: list[Path]) -> Iterator[Path]:
    folder = files[0].parent
    available = {
        p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    if set(files) == available:
        yield folder
        return
    with TemporaryDirectory(prefix="cog4d_frames_") as staging:
        for path in files:
            dest = Path(staging) / path.name
            try:
                dest.symlink_to(path.resolve())
            except OSError:
                shutil.copy2(path, dest)
        yield Path(staging)


def _request(prompt: Row, seed: int) -> Row:
    if "text" in prompt:
        if not prompt["text"].strip():
            raise ValueError("Empty SAM3 text prompt")
        return {"frame_index": seed, "text": prompt["text"]}
    point = "points" in prompt
    key, labels, width = (
        ("points", "point_labels", 2)
        if point
        else ("bounding_boxes", "bounding_box_labels", 4)
    )
    coords = np.asarray(prompt[key], dtype=np.float32).reshape(-1, width)
    if not len(coords) or len(coords) != len(prompt[labels]):
        raise ValueError(f"Invalid SAM3 {key} labels")
    if not np.all((coords >= 0) & (coords <= 1)):
        raise ValueError(f"Expected normalized SAM3 {key}")
    request = {"frame_index": seed, key: coords.tolist(), labels: prompt[labels]}
    if point:
        request["obj_id"] = int(prompt["obj_id"])
    elif len(coords) != 1 or np.any(coords[:, 2:] <= 0):
        raise ValueError("Expected one nonempty SAM3 box")
    return request


def _responses(predictor: Any, session: str, request: Row, steps: int) -> Iterator[Row]:
    predictor.handle_request(request={"type": "reset_session", "session_id": session})
    result = predictor.handle_request(
        request={"type": "add_prompt", "session_id": session, **request}
    )
    if "text" not in request:
        yield result
        if not steps:
            return
    yield from predictor.handle_stream_request(
        request={
            "type": "propagate_in_video",
            "session_id": session,
            "propagation_direction": "forward",
            "start_frame_index": request["frame_index"],
            "max_frame_num_to_track": steps,
        }
    )


def _candidates(
    output: Row,
    threshold: float,
    min_area: int,
    shape: tuple[int, ...],
    box: list[float] | None,
) -> list[Row]:
    candidates = []
    scores = np.asarray(output.get("out_probs", []), dtype=np.float32)
    masks = output.get("out_binary_masks", [])
    for i, obj_id in enumerate(output.get("out_obj_ids", [])):
        score = float(scores[i]) if i < len(scores) else 1.0
        if score < threshold or not len(masks):
            continue
        mask = np.asarray(masks[i], dtype=bool)
        if mask.ndim > 2:
            mask = np.squeeze(mask)
        if mask.ndim != 2:
            continue
        ys, xs = np.nonzero(mask)
        bounds = (
            [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            if len(xs)
            else None
        )
        if box is not None:
            if mask.shape != shape:
                raise RuntimeError("SAM3 bbox prompt mask shape mismatch")
            h, w = shape
            x, y, dx, dy = box
            x0, y0 = int(x * w), int(y * h)
            x1, y1 = int(np.ceil(x * w + dx * w)), int(np.ceil(y * h + dy * h))
            clipped = np.zeros_like(mask)
            clipped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
            mask = clipped
        area = int(mask.sum())
        if area >= min_area and (area or box is None):
            candidates.append(
                dict(
                    mask=mask,
                    area=area,
                    score=score,
                    sam3_native_obj_id=int(obj_id),
                    mask_bbox_xyxy=bounds,
                )
            )
    if box is None:
        return candidates
    if not candidates:
        raise RuntimeError("SAM3 bbox prompt produced no mask pixels inside bbox")
    return [max(candidates, key=lambda c: (c["area"], c["score"]))]


def _track(
    predictor: Any,
    session: str,
    prompts: list[Row],
    images: list[NDArray[Any]],
    threshold: float,
    min_area: int,
) -> tuple[dict[tuple[int, int], Row], dict[str, str]]:
    records: dict[tuple[int, int], Row] = {}
    labels: dict[str, str] = {}
    tokens: dict[str, int] = {}
    next_id = 0
    for index, prompt in enumerate(prompts):
        seed = int(prompt["frame_index"])
        steps = int(prompt.get("max_frame_num_to_track", len(images) - seed - 1))
        cutoff = float(prompt.get("confidence_threshold", threshold))
        if (
            not 0 <= seed < len(images)
            or steps < 0
            or cutoff < 0
            or not np.isfinite(cutoff)
        ):
            raise ValueError(f"Invalid SAM3 prompt at index {index}")
        request = _request(prompt, seed)
        token = prompt.get("track_token")
        if token and token not in tokens:
            tokens[token] = next_id
            next_id += 1
        offset = next_id
        box = request.get("bounding_boxes", [None])[0]
        for response in _responses(predictor, session, request, steps):
            frame = int(response["frame_index"])
            if not 0 <= frame < len(images):
                continue
            if box is not None and frame != seed:
                raise RuntimeError(
                    "SAM3 bbox prompt must only record the prompted frame"
                )
            for row in _candidates(
                response.get("outputs", {}),
                cutoff,
                min_area,
                images[frame].shape[:2],
                box,
            ):
                tid = tokens[token] if token else offset + row["sam3_native_obj_id"]
                next_id = max(next_id, tid + 1)
                labels[str(tid)] = str(
                    prompt.get("semantic_class") or prompt.get("text")
                )
                previous = records.get((frame, tid))
                if previous:
                    delta = row["score"] - previous["score"]
                    if delta <= 0 and (
                        delta < -1e-6 or row["area"] <= previous["area"]
                    ):
                        continue
                records[frame, tid] = dict(row, sam3_prompt_index=index)
    return records, labels


def run_sam3_tracking_native(
    image_files: list[Path],
    images_np: list[NDArray[Any]],
    prompts: list[Row],
    sam3_track_dir: Path,
    sam3_overlay_dir: None = None,
    sam3_ckpt: str | None = None,
    confidence_threshold: float = 0.5,
    min_area: int = 0,
    gpus_to_use: list[int] | None = None,
    bbox_prompts: list[Row] | None = None,
    semantic_point_prompts: list[Row] | None = None,
) -> tuple[dict[int, list[Row]], dict[str, str], dict[str, NDArray[Any]]]:
    """Track worker queries and write one lossless binary PNG per observation."""
    if not gpus_to_use:
        raise ValueError("SAM3 requires explicit GPU IDs")
    torch = import_module("torch")
    if torch.cuda.is_available():
        cuda = torch.backends.cuda
        cuda.enable_math_sdp(True)
        cuda.enable_flash_sdp(False)
        cuda.enable_mem_efficient_sdp(False)
        cuda.enable_cudnn_sdp(False)
    builder = import_module("sam3.model_builder")
    with _frames(image_files) as folder:
        predictor = builder.build_sam3_video_predictor(
            checkpoint_path=sam3_ckpt,
            apply_temporal_disambiguation=True,
            gpus_to_use=gpus_to_use,
        )
        try:
            session = predictor.handle_request(
                request={"type": "start_session", "resource_path": str(folder)}
            )["session_id"]
            try:
                queries = [
                    *prompts,
                    *(bbox_prompts or []),
                    *(semantic_point_prompts or []),
                ]
                records, labels = _track(
                    predictor,
                    session,
                    queries,
                    images_np,
                    confidence_threshold,
                    min_area,
                )
            finally:
                predictor.handle_request(
                    request={"type": "close_session", "session_id": session}
                )
        finally:
            predictor.shutdown()

    history: dict[int, list[Row]] = defaultdict(list)
    for (frame, tid), row in sorted(records.items()):
        stem = image_files[frame].stem
        path = sam3_track_dir / stem / f"{tid}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(row.pop("mask").astype(np.uint8) * 255).save(path)
        history[tid].append(dict(row, frame=stem))
    return (
        history,
        labels,
        {p.stem: im for p, im in zip(image_files, images_np, strict=True)},
    )
