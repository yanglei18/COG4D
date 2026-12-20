"""Run one Pi3X geometry stage in its declared Python environment."""

from __future__ import annotations

import gc
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

if __package__:
    from .common import worker_main
else:
    from common import worker_main


@contextmanager
def batched_dense_heads(model: Any, size: int, torch: Any) -> Iterator[None]:
    """Limit per-frame activation memory after full-sequence attention."""
    if not size:
        yield
        return
    if size < 0 or model.training:
        raise ValueError("Pi3X head batching requires eval mode and a positive size")

    def wrap(forward: Any) -> Any:
        def batch(x: Any, *, patch_h: int, patch_w: int) -> Any:
            if x.shape[0] <= size:
                return forward(x, patch_h=patch_h, patch_w=patch_w)
            chunks = [
                forward(block, patch_h=patch_h, patch_w=patch_w)
                for block in x.split(size, dim=0)
            ]
            if not all(isinstance(c, (list, tuple)) for c in chunks):
                raise TypeError("Expected a sequence of Pi3X dense head outputs")
            return [torch.cat(parts, dim=0) for parts in zip(*chunks, strict=True)]

        return batch

    with ExitStack() as stack:
        for head in (model.point_head, model.conf_head):
            stack.enter_context(patch.object(head, "forward", wrap(head.forward)))
        yield


def _torch_dtype(torch: Any, name: str) -> Any:
    normalized = name.strip().lower()
    choices = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return choices[normalized]
    except KeyError as error:
        raise ValueError(f"unsupported Pi3X dtype: {name!r}") from error


def _matrix4(value: Any) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.shape == (4, 4):
        return matrix
    if matrix.shape == (3, 4):
        result = np.eye(4, dtype=np.float32)
        result[:3] = matrix
        return result
    raise RuntimeError(f"Pi3X camera pose must be 3x4 or 4x4, got {matrix.shape}")


def _world_from_local(local: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    return local @ c2w[:3, :3].T + c2w[:3, 3]


def _load_pi3(checkpoint: str, device: Any, source_root: Path) -> Any:
    from pi3.models import pi3
    from safetensors.torch import load_file

    expected = source_root / "Pi3/pi3/models/pi3.py"
    if Path(pi3.__file__).resolve() != expected.resolve():
        raise RuntimeError("Pi3 was imported from outside the declared checkout")
    model = pi3.Pi3()
    model.load_state_dict(load_file(checkpoint), strict=True)
    return model.eval().to(device)


def run(job: dict[str, Any]) -> dict[str, Any]:
    family = job.get("model_family", "pi3x")
    if family not in ("pi3", "pi3x"):
        raise ValueError(f"Unknown geometry model family: {family}")
    if family == "pi3":
        if (
            job.get("chunk_size")
            or job.get("head_batch_size")
            or job.get("use_multimodal")
        ):
            raise ValueError("Pi3 requires full-sequence RGB without head batching")
        if Path(job["checkpoint_path"]).suffix != ".safetensors":
            raise ValueError("Pi3 requires a .safetensors checkpoint")

    import torch
    from sam4d_pipeline.geometry.processing import (
        compute_target_size,
        resize_pointmap,
    )
    from sam4d_pipeline.pi3x.runner import (
        load_pi3x_model,
        prepare_pi3x_inputs,
        resize_pi3x_conf,
        resize_pi3x_frame,
        run_pi3x_inference,
        run_pi3x_long_sequence,
    )

    frame_rows = list(job.get("frames", []))
    if not frame_rows:
        raise RuntimeError("Pi3X job has no frames")
    image_files = [Path(str(row["rgb_path"])) for row in frame_rows]
    missing = [path for path in image_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Pi3X input frames missing: {missing[:5]}")

    first_width = int(frame_rows[0]["width"])
    first_height = int(frame_rows[0]["height"])
    raw_target = job.get("target_size")
    if raw_target is None:
        target_size = compute_target_size(
            first_width,
            first_height,
            pixel_limit=int(job.get("pixel_limit", 255000)),
        )
    else:
        target_size = (int(raw_target[0]), int(raw_target[1]))
    if min(target_size) < 1:
        raise RuntimeError(f"invalid Pi3X target_size: {target_size}")

    device = torch.device(str(job["device"]))
    dtype = _torch_dtype(torch, str(job["dtype"]))
    checkpoint = str(job["checkpoint_path"])
    chunk_size = int(job.get("chunk_size", 0))
    head_batch_size = int(job.get("head_batch_size", 0))
    if head_batch_size < 0 or (head_batch_size and chunk_size):
        raise ValueError("Pi3X head batching and temporal chunks are exclusive")
    use_multimodal = bool(job.get("use_multimodal", False))
    if use_multimodal:
        raise RuntimeError(
            "COG4D Pi3X adapter does not infer multimodal conditions implicitly; "
            "provide RGB-only configuration or a dedicated condition adapter"
        )

    model = None
    try:
        if chunk_size > 0 and len(image_files) > chunk_size:
            result = run_pi3x_long_sequence(
                image_files=image_files,
                target_size=target_size,
                pi3_ckpt=checkpoint,
                use_multimodal=False,
                devices=[str(item) for item in job.get("devices", [str(device)])],
                dtype=dtype,
                return_raw_conf=True,
                chunk_size=chunk_size,
                overlap=int(job.get("chunk_overlap", 5)),
                max_alignment_points_per_frame=int(job.get("chunk_max_points", 20000)),
                keep_temp=bool(job.get("keep_chunk_temp", False)),
                temp_root=str(job["workspace"]),
                multimodal_conditions=None,
            )
            local_points = result["local_points"]
            conf = result["conf"]
            conf_raw = result["conf_raw"]
            camera_poses = result["camera_poses"]
            world_points = result["points"]
            orig_sizes = result["orig_sizes"]
        else:
            images, orig_sizes, _images_np, _conditions = prepare_pi3x_inputs(
                image_files,
                target_size,
                include_images_np=False,
                multimodal_conditions=None,
                return_conditions=True,
            )
            if family == "pi3":
                model = _load_pi3(checkpoint, device, Path(job["source_root"]))
            else:
                model = load_pi3x_model(checkpoint, device, use_multimodal=False)
            with batched_dense_heads(model, head_batch_size, torch):
                (
                    local_points,
                    conf,
                    conf_raw,
                    camera_poses,
                    world_points,
                ) = run_pi3x_inference(
                    model,
                    images,
                    device,
                    dtype,
                    return_raw_conf=True,
                    multimodal_conditions=None,
                )
        if camera_poses is None:
            raise RuntimeError("Pi3X did not return camera poses")

        workspace = Path(str(job["workspace"]))
        rows: list[dict[str, Any]] = []
        confidence_threshold = float(job.get("confidence_threshold", 0.0))
        for index, (record, original_size) in enumerate(
            zip(frame_rows, orig_sizes, strict=True)
        ):
            width, height = int(original_size[0]), int(original_size[1])
            local_tensor = local_points[index].detach().cpu()
            confidence_tensor = conf[index].detach().cpu()
            raw_tensor = conf_raw[index].detach().cpu()
            valid_tensor = confidence_tensor >= confidence_threshold
            local_resized, _depth, _raw_depth = resize_pi3x_frame(
                local_tensor,
                valid_tensor,
                (width, height),
            )
            confidence_resized = resize_pi3x_conf(
                confidence_tensor,
                (width, height),
            )
            raw_resized = resize_pi3x_conf(raw_tensor, (width, height))
            c2w = _matrix4(camera_poses[index].detach().cpu().numpy())
            if world_points is None:
                world_resized = _world_from_local(local_resized.numpy(), c2w)
            else:
                world_tensor = world_points[index].detach().cpu()
                world_resized = (
                    resize_pointmap(
                        world_tensor,
                        size=(height, width),
                    )
                    .cpu()
                    .numpy()
                )
            local_np = local_resized.numpy().astype(np.float32)
            confidence_np = confidence_resized.numpy().astype(np.float32)
            raw_np = raw_resized.numpy().astype(np.float32)
            world_np = np.asarray(world_resized, dtype=np.float32)
            validity = (
                np.isfinite(local_np).all(axis=-1)
                & np.isfinite(world_np).all(axis=-1)
                & (local_np[..., 2] > 0.0)
                & (confidence_np >= confidence_threshold)
            )
            artifact_path = workspace / f"frame_{index:06d}.npz"
            # The workspace is a transient subprocess handoff that is removed
            # immediately after the parent loads it. Compression only adds CPU
            # latency and does not affect the persisted COG4D artifact contract.
            np.savez(
                artifact_path,
                pointmap=local_np,
                confidence=np.clip(confidence_np, 0.0, 1.0),
                raw_confidence=raw_np,
                validity=validity.astype(np.bool_),
                c2w=c2w,
                world_points=world_np,
            )
            rows.append(
                {
                    "frame_id": str(record["frame_id"]),
                    "frame_index": int(record["frame_index"]),
                    "artifact_path": str(artifact_path),
                    "width": width,
                    "height": height,
                }
            )
        return {
            "frames": rows,
            **({"model_family": family} if family == "pi3" else {}),
            "target_size": [int(target_size[0]), int(target_size[1])],
            "call_chain": [
                "sam4d_pipeline.pi3x.runner.prepare_pi3x_inputs",
                "pi3.models.pi3.Pi3"
                if family == "pi3"
                else "sam4d_pipeline.pi3x.runner.load_pi3x_model",
                "sam4d_pipeline.pi3x.runner.run_pi3x_inference",
                "sam4d_pipeline.pi3x.runner.resize_pi3x_frame",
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
