"""Run one track-level SAM3D canonical completion job."""

from __future__ import annotations

import gc
import hashlib
import inspect
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from .common import worker_main
except ImportError:  # Direct execution by SourceRuntime.
    from common import worker_main


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        mask = np.load(path, allow_pickle=False)
    else:
        mask = np.asarray(Image.open(path).convert("L")) > 0
    mask = np.asarray(mask, dtype=np.bool_).squeeze()
    if mask.ndim != 2:
        raise RuntimeError(f"SAM3D mask must be 2D: {path} shape={mask.shape}")
    return mask


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (width, height), Image.Resampling.NEAREST
    )
    return np.asarray(resized) > 0


def _candidate_payload(candidate: dict[str, Any]) -> tuple[np.ndarray, ...]:
    rgb_path = Path(str(candidate["rgb_path"]))
    mask_path = Path(str(candidate["mask_path"]))
    pointmap_path = Path(str(candidate["pointmap_path"]))
    for path in (rgb_path, mask_path, pointmap_path):
        if not path.is_file():
            raise FileNotFoundError(f"SAM3D candidate artifact missing: {path}")
    pointmap = np.load(pointmap_path, allow_pickle=False).astype(np.float32)
    if pointmap.ndim != 3 or pointmap.shape[-1] != 3:
        raise RuntimeError(f"SAM3D pointmap must have shape [H,W,3]: {pointmap_path}")
    height, width = pointmap.shape[:2]
    image = Image.open(rgb_path).convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    image_np = np.asarray(image)
    mask = _resize_mask(_load_mask(mask_path), width, height)
    valid = np.isfinite(pointmap).all(axis=-1) & (pointmap[..., 2] > 0.0)
    support = int(np.count_nonzero(mask & valid))
    if support < 3:
        raise RuntimeError(
            f"SAM3D candidate has insufficient valid pointmap support: {support}"
        )
    return image_np, mask, pointmap


def _reset_rng(seed: int) -> None:
    """Seed preprocessing too. Upstream seeds Torch only after preprocessing."""
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def load_inference_model(job: dict[str, Any]) -> tuple[Any, Path]:
    """Load the expensive SAM3D model independently of one track request."""

    if job.get("reproducible_inference"):
        import torch

        # Use the same initialization for one-shot and preloaded models, before
        # any request exists. Custom CUDA kernels may still be nondeterministic.
        _reset_rng(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    from sam4d_pipeline.compat import install_kaolin_stub

    install_kaolin_stub()
    import inference as inference_module

    inference_module_path = Path(inspect.getfile(inference_module)).resolve()
    model = inference_module.Inference(str(job["checkpoint_path"]), compile=False)
    return model, inference_module_path


def _as_numpy(value: Any) -> np.ndarray:
    result = value
    for method_name in ("detach", "cpu"):
        method = getattr(result, method_name, None)
        if callable(method):
            result = method()
    numpy_method = getattr(result, "numpy", None)
    if callable(numpy_method):
        result = numpy_method()
    return np.asarray(result)


def _validated_seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("SAM3D random_seed must be an explicit non-negative integer")
    return value


def run_seeded_sam3d_inference(
    model: Any,
    image_np: np.ndarray,
    mask: np.ndarray,
    pointmap_tensor: Any,
    *,
    random_seed: int,
    stage1_only: bool = False,
    stage1_inference_steps: int | None = None,
    with_layout_postprocess: bool = True,
) -> dict[str, Any]:
    """Preserve the SAM4D inference options while explicitly forwarding seed.

    The pinned upstream helper hard-codes 42. Calling its underlying API here
    avoids modifying the external checkout or silently ignoring a run's seed.
    """

    seed = _validated_seed(random_seed)
    rgba = model.merge_mask_to_rgba(image_np, mask)
    return model._pipeline.run(
        rgba,
        None,
        seed,
        stage1_only=bool(stage1_only),
        with_mesh_postprocess=False,
        with_texture_baking=False,
        with_layout_postprocess=bool(with_layout_postprocess),
        use_vertex_color=True,
        stage1_inference_steps=stage1_inference_steps,
        pointmap=pointmap_tensor,
    )


def infer_pose_stage1(
    *,
    model: Any,
    image_np: np.ndarray,
    mask: np.ndarray,
    pointmap_tensor: Any,
    stage1_inference_steps: int | None,
    run_inference: Any,
    rotation_to_matrix: Any,
    random_seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run only SAM3D Stage-1 and return scale-free camera pose values."""

    output = run_inference(
        model,
        image_np,
        mask,
        pointmap_tensor,
        random_seed=random_seed,
        stage1_only=True,
        stage1_inference_steps=stage1_inference_steps,
        with_layout_postprocess=False,
    )
    rotation = _as_numpy(rotation_to_matrix(output["rotation"])).astype(np.float32)
    translation = _as_numpy(output["translation"]).reshape(-1)[:3].astype(np.float32)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise RuntimeError("SAM3D Stage-1 returned an invalid pose shape")
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise RuntimeError("SAM3D Stage-1 returned a non-finite pose")
    return {"rotation": rotation, "translation": translation}


def _runtime_provenance(inference_module_path: Path) -> dict[str, Any]:
    return {
        "resolved_inference_module_path": str(inference_module_path),
        "resolved_inference_module_sha256": _sha256_file(inference_module_path),
        "worker_executable": str(Path(sys.executable).resolve()),
        "worker_python_version": platform.python_version(),
        "actual_python_paths": [
            value
            for value in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if value
        ],
        "actual_conda_prefix": os.environ.get("CONDA_PREFIX"),
    }


def _run_pose_with_model(
    job: dict[str, Any],
    *,
    model: Any,
    inference_module_path: Path,
) -> dict[str, Any]:
    """Estimate ordered per-observation poses without mesh decoding or scale."""

    seed = _validated_seed(job.get("random_seed"))
    import torch
    from sam4d_pipeline.geometry.processing import to_pytorch3d_coords
    from sam4d_pipeline.sam3d.utils import sam3d_rotation_to_matrix

    candidates = list(job.get("candidates", []))
    if not candidates:
        raise RuntimeError("SAM3D pose job has no candidates")
    steps = (
        None
        if job.get("stage1_inference_steps") is None
        else int(job["stage1_inference_steps"])
    )
    outcomes: list[dict[str, Any]] = []
    for candidate in candidates:
        identity = {
            "frame_id": str(candidate.get("frame_id", "")),
            "frame_index": int(candidate.get("frame_index", -1)),
            "timestamp_seconds": float(candidate.get("timestamp_seconds", -1.0)),
        }
        try:
            image_np, mask, pointmap = _candidate_payload(candidate)
            pointmap_p3d = to_pytorch3d_coords(pointmap)
            pointmap_tensor = torch.from_numpy(
                np.asarray(pointmap_p3d, dtype=np.float32)
            )
            if job.get("reproducible_inference"):
                _reset_rng(seed)
            pose = infer_pose_stage1(
                model=model,
                image_np=image_np,
                mask=mask,
                pointmap_tensor=pointmap_tensor,
                stage1_inference_steps=steps,
                run_inference=run_seeded_sam3d_inference,
                rotation_to_matrix=sam3d_rotation_to_matrix,
                random_seed=seed,
            )
            outcomes.append(
                {
                    **identity,
                    "status": "success",
                    "rotation": pose["rotation"].tolist(),
                    "translation": pose["translation"].tolist(),
                }
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            outcomes.append(
                {
                    **identity,
                    "status": "failed",
                    "diagnostic_message": f"{type(error).__name__}: {error}",
                }
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return {
        "track_id": int(job["track_id"]),
        "track_uid": str(job["track_uid"]),
        "random_seed": seed,
        "outcomes": outcomes,
        "call_chain": [
            "inference.Inference",
            "cog4d.workers.sam3d_worker.run_seeded_sam3d_inference(stage1_only=True)",
        ],
        "runtime_provenance": _runtime_provenance(inference_module_path),
    }


def _run_completion_with_model(
    job: dict[str, Any],
    *,
    model: Any,
    inference_module_path: Path,
) -> dict[str, Any]:
    """Complete one logical track with an already loaded SAM3D model."""

    seed = _validated_seed(job.get("random_seed"))
    import torch
    from sam4d_pipeline.geometry.processing import to_pytorch3d_coords
    from sam4d_pipeline.mesh.colors import (
        extract_glb_mesh,
        select_sam3d_vertices_faces_colors,
    )
    from sam4d_pipeline.pipeline.mesh_quality import ensure_export_mesh_colors
    from sam4d_pipeline.sam3d.utils import sam3d_rotation_to_matrix

    candidates = list(job.get("candidates", []))
    if not candidates:
        raise RuntimeError("SAM3D job has no completion candidates")
    selected: dict[str, Any] | None = None
    image_np: np.ndarray | None = None
    mask: np.ndarray | None = None
    pointmap: np.ndarray | None = None
    failures: list[str] = []
    for candidate in candidates:
        try:
            image_np, mask, pointmap = _candidate_payload(candidate)
            selected = candidate
            break
        except (OSError, RuntimeError, ValueError) as error:
            failures.append(f"{candidate.get('frame_id')}: {error}")
    if selected is None or image_np is None or mask is None or pointmap is None:
        raise RuntimeError("no usable SAM3D candidate: " + "; ".join(failures))

    pointmap_p3d = to_pytorch3d_coords(pointmap)
    pointmap_t = torch.from_numpy(np.asarray(pointmap_p3d, dtype=np.float32))
    output: dict[str, Any] | None = None
    try:
        if job.get("reproducible_inference"):
            _reset_rng(seed)
        output = run_seeded_sam3d_inference(
            model,
            image_np,
            mask,
            pointmap_t,
            random_seed=seed,
            stage1_inference_steps=(
                None
                if job.get("stage1_inference_steps") is None
                else int(job["stage1_inference_steps"])
            ),
            with_layout_postprocess=bool(job.get("with_layout_postprocess", True)),
        )
        vertices, faces, colors, glb_vertices = select_sam3d_vertices_faces_colors(
            output
        )
        if vertices is None:
            glb_mesh = extract_glb_mesh(output)
            if glb_mesh is not None:
                vertices = np.asarray(glb_mesh.vertices, dtype=np.float32)
                faces = np.asarray(glb_mesh.faces, dtype=np.int64)
                try:
                    colors = np.asarray(glb_mesh.visual.vertex_colors)
                except (AttributeError, ValueError):
                    colors = None
                glb_vertices = True
        if vertices is None or faces is None:
            raise RuntimeError("SAM3D returned no mesh")
        vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        colors = ensure_export_mesh_colors(
            vertices,
            colors,
            pointmap_p3d,
            image_np,
            mask,
            int(job.get("max_points", 20000)),
            context=f"{selected['frame_id']}/cog4d_canonical_completion",
        )
        scale_raw = np.asarray(output["scale"].detach().cpu()).reshape(-1)
        scale_value = float(scale_raw[0])
        if scale_value <= 0.0 or not np.isfinite(scale_value):
            raise RuntimeError(f"SAM3D returned invalid scale: {scale_value}")
        rotation = (
            sam3d_rotation_to_matrix(output["rotation"])
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        translation = (
            output["translation"].detach().cpu().numpy().reshape(-1)[:3]
        ).astype(np.float32)
        workspace = Path(str(job["workspace"]))
        artifact_path = workspace / "canonical_object.npz"
        # This NPZ is a transient worker-to-orchestrator handoff. The canonical
        # PLY committed by the parent is the authenticated persistent artifact.
        np.savez(
            artifact_path,
            vertices=vertices,
            faces=faces,
            colors=np.asarray(colors, dtype=np.uint8)[:, :3],
            scale=np.full(3, scale_value, dtype=np.float32),
            rotation=rotation,
            translation=translation,
        )
        return {
            "track_id": int(job["track_id"]),
            "track_uid": str(job["track_uid"]),
            "random_seed": seed,
            "actual_reference_frame": str(selected["frame_id"]),
            "artifact_path": str(artifact_path),
            "glb_vertices": bool(glb_vertices),
            "call_chain": [
                "inference.Inference",
                "cog4d.workers.sam3d_worker.run_seeded_sam3d_inference",
                "sam4d_pipeline.mesh.colors.select_sam3d_vertices_faces_colors",
                "sam4d_pipeline.pipeline.mesh_quality.ensure_export_mesh_colors",
            ],
            "runtime_provenance": _runtime_provenance(inference_module_path),
        }
    finally:
        del output
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_with_model(
    job: dict[str, Any],
    *,
    model: Any,
    inference_module_path: Path,
) -> dict[str, Any]:
    """Dispatch an explicit completion or pose-only job on one loaded model."""

    job_kind = str(job.get("job_kind", "canonical_completion"))
    if job_kind == "pose_initialization":
        result = _run_pose_with_model(
            job,
            model=model,
            inference_module_path=inference_module_path,
        )
    elif job_kind == "canonical_completion":
        result = _run_completion_with_model(
            job,
            model=model,
            inference_module_path=inference_module_path,
        )
    else:
        raise RuntimeError(f"unsupported SAM3D job_kind: {job_kind}")
    if job.get("reproducible_inference"):
        result["reproducible_inference"] = True
    return result


def run(job: dict[str, Any]) -> dict[str, Any]:
    """One-shot compatibility path used when model preloading is disabled."""

    import torch

    model = None
    try:
        model, inference_module_path = load_inference_model(job)
        return run_with_model(
            job,
            model=model,
            inference_module_path=inference_module_path,
        )
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(worker_main(run))
