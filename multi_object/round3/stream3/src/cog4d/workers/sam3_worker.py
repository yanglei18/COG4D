"""Run one SAM3 video segmentation/tracking stage."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from .common import worker_main
except ImportError:  # pragma: no cover - direct worker-script execution
    from common import worker_main


def _normalized_xy(
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    coordinates: str,
) -> tuple[float, float]:
    if coordinates == "normalized":
        return x, y
    if coordinates != "pixels":
        raise ValueError(f"unsupported SAM3 query coordinate mode: {coordinates}")
    return x / float(width), y / float(height)


def _prompt(
    row: dict[str, Any],
    *,
    frame_index_by_id: dict[str, int],
    sizes_by_id: dict[str, tuple[int, int]],
    prompt_index: int,
    coordinates: str,
    frame_count: int,
    box_max_frames: int,
) -> dict[str, Any]:
    seed_frame_id = str(row["seed_frame_id"])
    seed_index = frame_index_by_id[seed_frame_id]
    width, height = sizes_by_id[seed_frame_id]
    kind = str(row["kind"])
    payload = dict(row["payload"])
    common = {
        "frame_index": seed_index,
        "prompt_kind": kind,
        "source": "cog4d_object_query",
        "semantic_class": str(payload.get("text") or row["query_id"]),
        "confidence_threshold": float(row["threshold"]),
    }
    if kind == "text":
        common["text"] = str(payload["text"])
        return common
    if kind == "box":
        x0, y0, x1, y1 = (float(value) for value in payload["box_xyxy"])
        nx0, ny0 = _normalized_xy(
            x0,
            y0,
            width=width,
            height=height,
            coordinates=coordinates,
        )
        nx1, ny1 = _normalized_xy(
            x1,
            y1,
            width=width,
            height=height,
            coordinates=coordinates,
        )
        common.update(
            {
                "bounding_boxes": [[nx0, ny0, nx1 - nx0, ny1 - ny0]],
                "bounding_box_labels": [1],
                "track_token": str(row.get("track_token") or row["query_id"]),
                # The audited SAM4D wrapper treats bbox masks as frame-local.
                # A caller must opt into a future compatible propagation path.
                "max_frame_num_to_track": box_max_frames,
            }
        )
        return common
    if kind == "point":
        points = [
            _normalized_xy(
                float(point[0]),
                float(point[1]),
                width=width,
                height=height,
                coordinates=coordinates,
            )
            for point in payload["points_xy"]
        ]
        common.update(
            {
                "points": [[float(x), float(y)] for x, y in points],
                "point_labels": [int(item) for item in payload["point_labels"]],
                "obj_id": prompt_index,
                "track_token": str(row.get("track_token") or row["query_id"]),
                "max_frame_num_to_track": max(frame_count - seed_index - 1, 0),
            }
        )
        return common
    raise ValueError(f"unsupported SAM3 query kind: {kind!r}")


def _gpu_ids(job: dict[str, Any]) -> list[int]:
    declared = job.get("gpu_ids")
    if declared is not None:
        result = [int(item) for item in declared]
    else:
        device = str(job["device"])
        if device == "cuda":
            result = [0]
        elif device.startswith("cuda:"):
            result = [int(device.split(":", 1)[1])]
        else:
            result = []
    if not result:
        raise RuntimeError("SAM3 requires at least one configured CUDA GPU ID")
    return result


def run(job: dict[str, Any]) -> dict[str, Any]:
    import sam3.model_builder as sam3_builder
    from sam4d_pipeline.sam3 import tracker as tracker_module

    from cog4d.backends.sam3_compat import PointPromptCacheWarmup

    frame_rows = list(job.get("frames", []))
    query_rows = list(job.get("queries", []))
    if not frame_rows or not query_rows:
        raise RuntimeError("SAM3 job requires frames and object queries")
    image_files = [Path(str(row["rgb_path"])) for row in frame_rows]
    missing = [path for path in image_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"SAM3 input frames missing: {missing[:5]}")
    images_np = [np.asarray(Image.open(path).convert("RGB")) for path in image_files]
    frame_index_by_id = {
        str(row["frame_id"]): int(row["frame_index"]) for row in frame_rows
    }
    source_stem_to_frame_id = {
        Path(str(row["rgb_path"])).stem: str(row["frame_id"]) for row in frame_rows
    }
    if len(source_stem_to_frame_id) != len(frame_rows):
        raise RuntimeError("SAM3 input paths must have unique file stems")
    sizes_by_id = {
        str(row["frame_id"]): (int(row["width"]), int(row["height"]))
        for row in frame_rows
    }
    coordinates = str(job.get("query_coordinates", "pixels"))
    box_max_frames = int(job.get("box_max_frame_num_to_track", 0))
    prompts = [
        _prompt(
            row,
            frame_index_by_id=frame_index_by_id,
            sizes_by_id=sizes_by_id,
            prompt_index=index,
            coordinates=coordinates,
            frame_count=len(frame_rows),
            box_max_frames=box_max_frames,
        )
        for index, row in enumerate(query_rows)
    ]
    workspace = Path(str(job["workspace"]))
    track_root = workspace / "sam3_tracks"
    point_prompt_cache_warmup = bool(job.get("point_prompt_cache_warmup", True))

    def run_tracker() -> tuple[Any, Any, Any]:
        return tracker_module.run_sam3_tracking_native(
            image_files=image_files,
            images_np=images_np,
            prompts=prompts,
            sam3_track_dir=track_root,
            sam3_overlay_dir=None,
            sam3_ckpt=str(job["checkpoint_path"]),
            confidence_threshold=float(job.get("confidence_threshold", 0.5)),
            min_area=int(job.get("min_area", 0)),
            gpus_to_use=_gpu_ids(job),
            bbox_prompts=None,
            semantic_point_prompts=None,
        )

    if point_prompt_cache_warmup:
        original_builder = sam3_builder.build_sam3_video_predictor

        def build_compatible_predictor(*args: Any, **kwargs: Any) -> Any:
            predictor = original_builder(*args, **kwargs)
            return PointPromptCacheWarmup(
                predictor,
                last_frame_index=len(frame_rows) - 1,
            )

        sam3_builder.build_sam3_video_predictor = build_compatible_predictor
        try:
            history, tracks_meta, _images = run_tracker()
        finally:
            sam3_builder.build_sam3_video_predictor = original_builder
    else:
        history, tracks_meta, _images = run_tracker()

    result_tracks: list[dict[str, Any]] = []
    for native_id, observations in sorted(
        history.items(), key=lambda item: int(item[0])
    ):
        rows = list(observations or [])
        if not rows:
            continue
        prompt_index = int(rows[0].get("sam3_prompt_index", -1))
        if prompt_index < 0 or prompt_index >= len(query_rows):
            raise RuntimeError(
                "SAM3 returned invalid prompt index "
                f"{prompt_index} for track {native_id}"
            )
        query = query_rows[prompt_index]
        output_observations: list[dict[str, Any]] = []
        for observation in rows:
            source_stem = str(observation["frame"])
            try:
                frame_id = source_stem_to_frame_id[source_stem]
            except KeyError as error:
                raise RuntimeError(
                    f"SAM3 returned unknown source frame stem: {source_stem}"
                ) from error
            mask_path = track_root / source_stem / f"{int(native_id)}.png"
            if not mask_path.is_file():
                raise FileNotFoundError(f"SAM3 mask artifact missing: {mask_path}")
            output_observations.append(
                {
                    "frame_id": frame_id,
                    "frame_index": frame_index_by_id[frame_id],
                    "mask_path": str(mask_path),
                    "score": float(observation.get("score", 1.0)),
                    "bbox_xyxy": observation.get("mask_bbox_xyxy"),
                }
            )
        result_tracks.append(
            {
                "native_object_id": str(int(native_id)),
                "query_id": str(query["query_id"]),
                "track_token": query.get("track_token"),
                "semantic_label": str(
                    tracks_meta.get(str(int(native_id)))
                    or dict(query["payload"]).get("text")
                    or query["query_id"]
                ),
                "observations": output_observations,
            }
        )
    call_chain = [
        "sam4d_pipeline.sam3.tracker.run_sam3_tracking_native",
        "sam3.model_builder.build_sam3_video_predictor",
    ]
    if point_prompt_cache_warmup:
        call_chain.extend(
            [
                "cog4d.backends.sam3_compat.PointPromptCacheWarmup",
                "predictor.propagate_in_video",
            ]
        )
    return {"tracks": result_tracks, "call_chain": call_chain}


if __name__ == "__main__":
    sys.exit(worker_main(run))
