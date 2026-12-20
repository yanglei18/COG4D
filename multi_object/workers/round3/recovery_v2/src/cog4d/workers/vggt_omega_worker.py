"""Run official VGGT-Omega RGB geometry inference on one uniform image batch."""

from __future__ import annotations

import gc
import random
import sys
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from .common import worker_main
except ImportError:  # Direct execution by SourceRuntime.
    from common import worker_main


def _validate_frames(rows: list[dict[str, Any]]) -> tuple[int, int]:
    if not rows:
        raise ValueError("VGGT-Omega job has no frames")
    sizes = set()
    identities = set()
    for row in rows:
        identity = str(row["frame_id"])
        if identity in identities:
            raise ValueError(f"duplicate VGGT-Omega frame_id: {identity}")
        identities.add(identity)
        with Image.open(str(row["rgb_path"])) as image:
            size = image.size
        if size != (int(row["width"]), int(row["height"])):
            raise ValueError("VGGT-Omega declared dimensions disagree with RGB image")
        width, height = size
        if not 0.5 <= height / width <= 2.0:
            raise ValueError("VGGT-Omega aspect ratio would require center cropping")
        sizes.add(size)
    if len(sizes) != 1:
        raise ValueError("VGGT-Omega requires same-size images to avoid padding")
    return sizes.pop()


def _resize_scalar(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(np.asarray(values, dtype=np.float32)).resize(
            size, Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )


def _restore_geometry(
    depth: np.ndarray,
    confidence: np.ndarray,
    intrinsics: np.ndarray,
    w2c: np.ndarray,
    size: tuple[int, int],
    threshold: float,
) -> dict[str, np.ndarray]:
    """Restore full-image pixel centers and unproject depth in camera coordinates."""
    if depth.ndim != 2 or confidence.shape != depth.shape:
        raise ValueError("VGGT-Omega depth/confidence grids must agree")
    height, width = depth.shape
    original_width, original_height = size
    k = np.asarray(intrinsics, dtype=np.float32)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("invalid VGGT-Omega intrinsics")
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("VGGT-Omega focal lengths must be positive")
    sx, sy = original_width / width, original_height / height
    # PIL resize maps destination integer centers via (p + .5) / scale - .5.
    resize_transform = np.array(
        [[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]],
        dtype=np.float32,
    )
    k = resize_transform @ k
    extrinsics = np.asarray(w2c, dtype=np.float32)
    if extrinsics.shape != (3, 4) or not np.isfinite(extrinsics).all():
        raise ValueError("VGGT-Omega w2c must be a finite 3x4 matrix")
    homogeneous = np.eye(4, dtype=np.float32)
    homogeneous[:3] = extrinsics
    c2w = np.linalg.inv(homogeneous).astype(np.float32)
    restored_depth = _resize_scalar(depth, size)
    restored_confidence = _resize_scalar(confidence, size)
    yy, xx = np.indices((original_height, original_width), dtype=np.float32)
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    local = (pixels @ np.linalg.inv(k).T) * restored_depth[..., None]
    world = local @ c2w[:3, :3].T + c2w[:3, 3]
    validity = (
        np.isfinite(local).all(axis=-1)
        & np.isfinite(world).all(axis=-1)
        & np.isfinite(restored_confidence)
        & (restored_depth > 0)
        & (restored_confidence >= threshold)
    )
    return {
        "pointmap": local.astype(np.float32),
        "world_points": world.astype(np.float32),
        "c2w": c2w,
        "intrinsics": k,
        "confidence": restored_confidence,
        "raw_confidence": restored_confidence.copy(),
        "validity": validity,
    }


def run(job: dict[str, Any]) -> dict[str, Any]:
    rows = list(job.get("frames", []))
    original_size = _validate_frames(rows)
    workspace = Path(str(job["workspace"]))
    paths = [workspace / f"frame_{i:06d}.npz" for i in range(len(rows))]
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"VGGT-Omega refuses to overwrite {path}")
    mode = str(job.get("preprocess_mode", "balanced"))
    if mode not in {"balanced", "max_size"}:
        raise ValueError(f"unsupported VGGT-Omega preprocess_mode: {mode}")
    resolution = job.get("image_resolution", 416)
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, int)
        or resolution <= 0
        or resolution % 16
    ):
        raise ValueError(
            "VGGT-Omega image_resolution must be a positive multiple of 16"
        )
    threshold = float(job.get("confidence_threshold", 1.0))
    if not np.isfinite(threshold):
        raise ValueError("VGGT-Omega confidence_threshold must be finite")
    seed = job.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("VGGT-Omega seed must be an integer in [0, 2**32)")

    import torch
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    dtype_names = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    dtype_name = str(job.get("dtype", "float32")).lower()
    if dtype_name not in dtype_names:
        raise ValueError(f"unsupported VGGT-Omega dtype: {dtype_name}")
    dtype = dtype_names[dtype_name]
    device = torch.device(str(job["device"]))
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("VGGT-Omega CPU inference requires float32")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = None
    try:
        images = load_and_preprocess_images(
            [str(row["rgb_path"]) for row in rows],
            mode=mode,
            image_resolution=resolution,
            patch_size=16,
        )
        if images.ndim != 4 or images.shape[:2] != (len(rows), 3):
            raise ValueError("unexpected VGGT-Omega preprocessed image shape")
        target_height, target_width = images.shape[-2:]
        model = VGGTOmega(autocast=False)
        state = torch.load(
            str(job["checkpoint_path"]), map_location="cpu", weights_only=True
        )
        for key in ("state_dict", "model"):
            if isinstance(state, Mapping) and key in state:
                state = state[key]
        model.load_state_dict(state, strict=True)
        del state
        model = model.to(device).eval()
        amp = (
            nullcontext()
            if dtype == torch.float32
            else torch.autocast(device_type=device.type, dtype=dtype)
        )
        with torch.inference_mode(), amp:
            predictions = model(images.to(device))
        with torch.inference_mode():
            extrinsics, intrinsics = encoding_to_camera(
                predictions["pose_enc"].float(), (target_height, target_width)
            )

        def as_numpy(value: Any) -> np.ndarray:
            return value.detach().float().cpu().numpy()

        depth = as_numpy(predictions["depth"])
        confidence = as_numpy(predictions["depth_conf"])
        w2c, k = as_numpy(extrinsics), as_numpy(intrinsics)
        grid_shape = (1, len(rows), target_height, target_width)
        if depth.shape != (*grid_shape, 1) or confidence.shape != grid_shape:
            raise ValueError("unexpected VGGT-Omega depth/confidence output shape")
        if w2c.shape != (1, len(rows), 3, 4) or k.shape != (1, len(rows), 3, 3):
            raise ValueError("unexpected VGGT-Omega camera output shape")
        workspace.mkdir(parents=True, exist_ok=True)
        result_rows = []
        for index, (record, path) in enumerate(zip(rows, paths, strict=True)):
            arrays = _restore_geometry(
                depth[0, index, ..., 0],
                confidence[0, index],
                k[0, index],
                w2c[0, index],
                original_size,
                threshold,
            )
            # Exclusive creation protects existing artifacts even during a race.
            with path.open("xb") as handle:
                np.savez(handle, **arrays)
            result_rows.append(
                {
                    "frame_id": str(record["frame_id"]),
                    "frame_index": int(
                        record.get("frame_index", record.get("index", index))
                    ),
                    "artifact_path": str(path),
                    "width": original_size[0],
                    "height": original_size[1],
                }
            )
        return {
            "frames": result_rows,
            "target_size": [target_width, target_height],
            "confidence_semantics": "native_expp1",
            "confidence_threshold": threshold,
            "seed": seed,
            "preprocess_mode": mode,
            "image_resolution": resolution,
            "patch_size": 16,
            "coordinate_convention": "opencv_camera_local_integer_pixel_centers",
            "call_chain": [
                "vggt_omega.utils.load_fn.load_and_preprocess_images",
                "vggt_omega.models.VGGTOmega",
                "vggt_omega.utils.pose_enc.encoding_to_camera",
            ],
        }
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(worker_main(run))
