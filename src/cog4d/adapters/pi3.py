"""Pi3/Pi3X tensor conventions for RGB geometry workers."""

from __future__ import annotations

import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Size = tuple[int, int]
Sim3 = tuple[float, NDArray[Any], NDArray[Any]]


def compute_target_size(width: int, height: int, pixel_limit: int = 255000) -> Size:
    if pixel_limit <= 0:
        pixel_limit = 255000
    scale = math.sqrt(pixel_limit / (width * height))
    w, h = width * scale, height * scale
    x, y = round(w / 14), round(h / 14)
    while x * y * 196 > pixel_limit:
        if x / y > w / h:
            x -= 1
        else:
            y -= 1
    return 14 * max(x, 1), 14 * max(y, 1)


def prepare_pi3x_inputs(
    image_files: list[Path],
    target_size: Size,
    include_images_np: bool = True,
    multimodal_conditions: Any = None,
    return_conditions: bool = False,
) -> tuple[Any, list[Size], list[NDArray[Any]], Any]:
    torch = import_module("torch")
    sizes, originals, tensors = [], [], []
    for path in image_files:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            sizes.append(rgb.size)
            if include_images_np:
                originals.append(np.array(rgb))
            pixels = np.array(rgb.resize(target_size, Image.Resampling.LANCZOS))
            chw = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
            tensors.append(chw.to(torch.get_default_dtype()).div(255))
    conditions: dict[str, Any] = {}
    for key, n in (("intrinsics", 3), ("poses", 4)):
        value = (multimodal_conditions or {}).get(key)
        if value is None:
            continue
        matrices = np.array(value, dtype=np.float64)
        if matrices.shape != (len(sizes), n, n):
            raise ValueError(f"Invalid {key} shape {matrices.shape}")
        if key == "intrinsics":
            for matrix, (w, h) in zip(matrices, sizes, strict=True):
                matrix[0, [0, 2]] *= target_size[0] / w
                matrix[1, [1, 2]] *= target_size[1] / h
        conditions[key] = torch.from_numpy(matrices.astype(np.float32))[None]
    return (
        torch.stack(tensors)[None],
        sizes,
        originals,
        conditions if return_conditions else None,
    )


def load_pi3x_model(pi3_ckpt: str, device: Any, use_multimodal: bool = False) -> Any:
    if str(pi3_ckpt).endswith(".safetensors"):
        state = import_module("safetensors.torch").load_file(str(pi3_ckpt))
    else:
        state = import_module("torch").load(
            pi3_ckpt, map_location="cpu", weights_only=True
        )
    model = import_module("pi3.models.pi3x").Pi3X(use_multimodal=use_multimodal)
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def run_pi3x_inference(
    pi3_model: Any,
    imgs: Any,
    device: Any,
    dtype: Any,
    return_raw_conf: bool = False,
    multimodal_conditions: Any = None,
) -> tuple[Any, ...]:
    torch = import_module("torch")
    cuda = torch.device(device).type == "cuda"
    kwargs = {
        k: v.to(device)
        for k, v in (multimodal_conditions or {}).items()
        if v is not None
    }
    with (
        torch.no_grad(),
        torch.amp.autocast("cuda", dtype=dtype) if cuda else nullcontext(),
    ):
        output = pi3_model(imgs=imgs.to(device), **kwargs)
    raw = output["conf"][0, ..., 0].detach().cpu()
    local = output["local_points"][0].detach().cpu()
    extra = tuple(
        None if output.get(k) is None else output[k][0].detach().cpu()
        for k in ("camera_poses", "points")
    )
    del output, kwargs
    if cuda:
        torch.cuda.empty_cache()
    return (local, raw.sigmoid(), *((raw,) if return_raw_conf else ()), *extra)


def _nearest(chw: Any, size: Size) -> Any:
    return import_module("torch.nn.functional").interpolate(
        chw[None], size=size, mode="nearest"
    )[0]


def resize_pointmap(pointmap: Any, size: Size) -> Any:
    points = _nearest(pointmap.permute(2, 0, 1), size).permute(1, 2, 0)
    points[~points[..., 2].isfinite()] = float("nan")
    return points


def resize_pi3x_frame(
    local_points: Any, conf_mask: Any, orig_size: Size
) -> tuple[Any, Any, Any]:
    w, h = orig_size
    if local_points.shape[0] >= h and local_points.shape[1] >= w:
        points = local_points[:h, :w].detach().cpu().float()
        z = points[..., 2]
        return (
            points,
            z.masked_fill(~conf_mask[:h, :w].detach().cpu().bool(), 0),
            z.masked_fill(~z.isfinite(), 0),
        )
    z = local_points[..., 2]
    depths = _nearest(
        import_module("torch").stack([z.masked_fill(~conf_mask, 0), z]), (h, w)
    )
    return resize_pointmap(local_points, (h, w)), depths[0], depths[1]


def resize_pi3x_conf(conf_map: Any, orig_size: Size) -> Any:
    torch = import_module("torch")
    grid = torch.as_tensor(conf_map, dtype=torch.float32)
    w, h = orig_size
    if grid.shape[0] >= h and grid.shape[1] >= w:
        return grid[:h, :w].detach().cpu()
    resized = torch.nn.functional.interpolate(
        grid[None, None], size=(h, w), mode="bilinear", align_corners=False
    )
    return resized[0, 0].detach().cpu()


def _fit_sim3(
    source: NDArray[Any], target: NDArray[Any], weights: NDArray[Any]
) -> Sim3:
    if len(source) < 4:
        raise RuntimeError("Insufficient overlap for Pi3X chunk alignment")
    w = np.maximum(weights.astype(np.float64), 1e-8)
    w /= w.sum()
    a, b = source.astype(np.float64), target.astype(np.float64)
    ca, cb = (np.sum(p * w[:, None], axis=0) for p in (a, b))
    a -= ca
    b -= cb
    variance = np.sum(w * np.sum(a**2, axis=1))
    if variance <= 1e-8:
        raise RuntimeError("Degenerate Pi3X overlap")
    u, values, vt = np.linalg.svd((w[:, None] * a).T @ b)
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    rotation = vt.T @ u.T
    scale = float(values.sum() / variance)
    translation = cb - scale * (rotation @ ca)
    return scale, rotation.astype(np.float32), translation.astype(np.float32)


def _align(left: Any, right: Any, start: int, overlap: int, limit: int) -> Sim3:
    samples = []
    for j in range(overlap):
        a, b = (
            chunk["points"][i].numpy() for chunk, i in ((left, j - overlap), (right, j))
        )
        x, y = (
            chunk["conf"][i].numpy() for chunk, i in ((left, j - overlap), (right, j))
        )
        ok = (
            np.isfinite(a).all(-1)
            & np.isfinite(b).all(-1)
            & np.isfinite(x)
            & np.isfinite(y)
        )
        if not ok.any():
            continue
        cutoff = 0.1 * min(float(np.median(x[ok])), float(np.median(y[ok])))
        ids = np.flatnonzero(ok & (x > cutoff) & (y > cutoff))
        if len(ids) > limit:
            ids = np.random.default_rng(start + j).choice(ids, limit, replace=False)
        samples.append(
            (
                b.reshape(-1, 3)[ids],
                a.reshape(-1, 3)[ids],
                np.sqrt(x.ravel()[ids] * y.ravel()[ids]),
            )
        )
    if not samples:
        raise RuntimeError("No finite points in Pi3X overlap")
    return _fit_sim3(*(np.concatenate(col) for col in zip(*samples, strict=True)))


def _chunk_ranges(n: int, size: int, overlap: int) -> list[Size]:
    if not 0 < overlap < size:
        raise ValueError("Expected 0 < overlap < chunk_size")
    return [(i, min(i + size, n)) for i in range(0, n - overlap, size - overlap)]


def run_pi3x_long_sequence(
    image_files: list[Path],
    target_size: Size,
    pi3_ckpt: str,
    use_multimodal: bool,
    devices: list[str],
    dtype: Any,
    return_raw_conf: bool,
    chunk_size: int,
    overlap: int,
    max_alignment_points_per_frame: int,
    keep_temp: bool,
    temp_root: str,
    multimodal_conditions: Any = None,
) -> dict[str, Any]:
    """Run contiguous windows per device, then align and stitch in temporal order."""
    if not devices or use_multimodal or multimodal_conditions is not None:
        raise ValueError("Chunked Pi3X needs RGB input and at least one device")
    torch = import_module("torch")
    windows = _chunk_ranges(len(image_files), chunk_size, overlap)
    names = ("local_points", "conf", "conf_raw", "camera_poses", "points")
    Path(temp_root).mkdir(parents=True, exist_ok=True)
    folder = (
        nullcontext(tempfile.mkdtemp(prefix="pi3x_long_", dir=temp_root))
        if keep_temp
        else tempfile.TemporaryDirectory(prefix="pi3x_long_", dir=temp_root)
    )
    with folder as tmp:
        paths = [Path(tmp) / f"chunk_{i:06d}.pt" for i in range(len(windows))]

        def process(slot: int) -> None:
            device = devices[slot]
            model = load_pi3x_model(pi3_ckpt, device)
            for i in range(slot, len(windows), len(devices)):
                lo, hi = windows[i]
                inputs, sizes, _, _ = prepare_pi3x_inputs(
                    image_files[lo:hi], target_size, False
                )
                outputs = run_pi3x_inference(model, inputs, device, dtype, True)
                if outputs[-1] is None or outputs[-2] is None:
                    raise RuntimeError("Pi3X stitching requires world points and poses")
                torch.save(
                    dict(zip(names, outputs, strict=True), orig_sizes=sizes), paths[i]
                )
                del inputs, outputs

        slots = min(len(devices), len(windows))
        with ThreadPoolExecutor(max_workers=slots) as pool:
            list(pool.map(process, range(slots)))

        scale, rot, shift = (
            1.0,
            np.eye(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
        )
        previous = None
        result: dict[str, Any] = {k: [] for k in (*names, "orig_sizes")}
        for i, (lo, hi) in enumerate(windows):
            data = torch.load(paths[i], map_location="cpu", weights_only=True)
            if previous is not None:
                s, r, t = _align(
                    previous, data, lo, overlap, max(1, max_alignment_points_per_frame)
                )
                shift = scale * (rot @ t) + shift
                scale, rot = scale * s, rot @ r
            previous = data
            rotation, offset = torch.from_numpy(rot), torch.from_numpy(shift)
            for j in range(hi - lo):
                frame = j + lo
                # At a tie the earlier chunk owns the frame.
                owner = min(
                    (
                        k
                        for k, (lbound, ubound) in enumerate(windows)
                        if lbound <= frame < ubound
                    ),
                    key=lambda k: abs(2 * frame - sum(windows[k]) + 1),
                )
                if owner != i:
                    continue
                pose = data["camera_poses"][j].clone().float()
                pose[:3, :3] = rotation @ pose[:3, :3]
                pose[:3, 3] = scale * (rotation @ pose[:3, 3]) + offset
                world = data["points"][j].float()
                aligned = scale * (world.reshape(-1, 3) @ rotation.T) + offset
                result["points"].append(aligned.reshape_as(world))
                result["camera_poses"].append(pose)
                result["local_points"].append((data["local_points"][j] * scale).float())
                result["orig_sizes"].append(data["orig_sizes"][j])
                for key in ("conf", "conf_raw"):
                    result[key].append(data[key][j].float().clone())
        for key in names:
            result[key] = torch.stack(result[key])
        if not return_raw_conf:
            result["conf_raw"] = None
        return result
