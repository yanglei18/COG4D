"""Run one MASt3R observation-to-render matching job."""

from __future__ import annotations

import gc
import hashlib
import sys
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _inside_artifact_root(root: Path, relative_path: object) -> Path:
    relative = Path(str(relative_path))
    if relative.is_absolute():
        raise RuntimeError("MASt3R worker requires artifact-root-relative paths")
    resolved = (root / relative).resolve()
    if root not in resolved.parents or not resolved.is_file():
        raise FileNotFoundError(
            f"MASt3R artifact is missing or escapes artifact_root: {resolved}"
        )
    return resolved


def _verify_sha256(path: Path, expected: object) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != str(expected):
        raise RuntimeError(f"MASt3R worker artifact hash mismatch: {path}")


def _artifact_path(root: Path, artifact: Mapping[str, Any]) -> Path:
    path = _inside_artifact_root(root, artifact["path"])
    _verify_sha256(path, artifact["sha256"])
    return path


def _load_rgb(
    root: Path,
    artifact: Mapping[str, Any],
    grid: Mapping[str, Any],
) -> np.ndarray:
    path = _artifact_path(root, artifact)
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    width, height = (int(item) for item in grid["processed_resolution"])
    if image.shape != (height, width, 3):
        raise RuntimeError(
            "MASt3R image shape contradicts processed grid: "
            f"image={image.shape} grid={(height, width, 3)}"
        )
    return image


def _load_support(
    root: Path,
    artifact: Mapping[str, Any] | None,
    *,
    width: int,
    height: int,
) -> np.ndarray | None:
    if artifact is None:
        return None
    path = _artifact_path(root, artifact)
    support = np.asarray(np.load(path, allow_pickle=False), dtype=np.bool_).squeeze()
    if support.shape != (height, width):
        raise RuntimeError(
            "MASt3R support shape contradicts processed grid: "
            f"support={support.shape} grid={(height, width)}"
        )
    return support


def _inverse_align_corners(
    points: np.ndarray,
    *,
    matcher_resolution: tuple[int, int],
    processed_resolution: tuple[int, int],
) -> np.ndarray:
    """Map audited MASt3R matcher coordinates back to a processed raster."""

    matcher_width, matcher_height = matcher_resolution
    processed_width, processed_height = processed_resolution
    result = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    if processed_width == 1:
        result[:, 0] = 0.0
    else:
        result[:, 0] *= (processed_width - 1) / max(matcher_width - 1, 1)
    if processed_height == 1:
        result[:, 1] = 0.0
    else:
        result[:, 1] *= (processed_height - 1) / max(matcher_height - 1, 1)
    result[:, 0] = np.clip(result[:, 0], 0.0, processed_width - 1)
    result[:, 1] = np.clip(result[:, 1], 0.0, processed_height - 1)
    return result


def _grid_coordinate(xy: np.ndarray, grid: Mapping[str, Any]) -> tuple[float, float]:
    x_coordinate, y_coordinate = (float(item) for item in xy)
    if str(grid["pixel_center_convention"]) == "half_integer_centers":
        x_coordinate += 0.5
        y_coordinate += 0.5
    if str(grid["pixel_index_convention"]).endswith("_yx"):
        return y_coordinate, x_coordinate
    return x_coordinate, y_coordinate


def _support_at(support: np.ndarray | None, xy: np.ndarray) -> bool:
    if support is None:
        return True
    x_coordinate = int(round(float(xy[0])))
    y_coordinate = int(round(float(xy[1])))
    return (
        0 <= y_coordinate < support.shape[0]
        and 0 <= x_coordinate < support.shape[1]
        and bool(support[y_coordinate, x_coordinate])
    )


def _normalized_confidences(
    values: np.ndarray,
    *,
    min_weight: float,
    power: float,
) -> np.ndarray:
    """Mirror the audited SAM4D confidence-to-weight policy in [0, 1]."""

    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    finite_values = raw[finite]
    minimum = float(np.clip(min_weight, 0.0, 1.0))
    if finite_values.size == 0:
        return np.full(raw.shape, minimum, dtype=np.float64)
    q05 = float(np.quantile(finite_values, 0.05))
    q95 = float(np.quantile(finite_values, 0.95))
    if q95 > q05 + 1e-12:
        normalized = np.clip((raw - q05) / (q95 - q05), 0.0, 1.0)
    else:
        normalized = np.where(finite, 1.0, 0.0)
    normalized = np.where(np.isfinite(normalized), normalized, 0.0)
    weights = minimum + (1.0 - minimum) * np.power(normalized, max(power, 0.0))
    weights = np.where(finite, weights, minimum)
    return np.asarray(np.clip(weights, minimum, 1.0), dtype=np.float64)


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{name} must be a JSON object")
    return value


def _adapter() -> Any:
    try:
        return import_module("cog4d.adapters.mast3r")
    except ModuleNotFoundError as exc:
        if exc.name not in ("cog4d", "cog4d.adapters", "cog4d.adapters.mast3r"):
            raise
        return import_module("cog4d_native.mast3r")


def _load_mast3r_runtime() -> tuple[
    Any,
    Callable[..., Any],
    Callable[..., Any],
]:
    """Import the model runtime only inside the isolated worker process."""

    torch = import_module("torch")

    module = _adapter()
    return torch, module._prepare_mast3r_matcher, module._run_mast3r_matches


def _load_pair(
    request: Mapping[str, Any],
    root: Path,
    cache: dict[tuple[Any, ...], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    def image(role: str) -> np.ndarray:
        artifact = _mapping(request.get(f"{role}_image"), f"{role}_image")
        grid = _mapping(request.get(f"{role}_grid"), f"{role}_grid")
        # Different candidate directories can contain the same observation.
        # Check the bytes at each path even on a decode-cache hit.
        key = (role, str(artifact["sha256"]), tuple(grid["processed_resolution"]))
        if key in cache:
            _artifact_path(root, artifact)
        else:
            if len(cache) >= 6:
                del cache[next(iter(cache))]
            cache[key] = _load_rgb(root, artifact, grid)
        return cache[key]

    return image("observation"), image("rendering")


def _translate_matches(
    request: Mapping[str, Any],
    *,
    job: Mapping[str, Any],
    artifact_root: Path,
    result: tuple[Any, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    observation_grid = _mapping(request.get("observation_grid"), "observation_grid")
    rendering_grid = _mapping(request.get("rendering_grid"), "rendering_grid")
    observation_width, observation_height = (
        int(item) for item in observation_grid["processed_resolution"]
    )
    rendering_width, rendering_height = (
        int(item) for item in rendering_grid["processed_resolution"]
    )
    observation_mask = _load_support(
        artifact_root,
        (
            None
            if request.get("observation_mask") is None
            else _mapping(request["observation_mask"], "observation_mask")
        ),
        width=observation_width,
        height=observation_height,
    )
    rendering_validity = _load_support(
        artifact_root,
        (
            None
            if request.get("rendering_validity") is None
            else _mapping(request["rendering_validity"], "rendering_validity")
        ),
        width=rendering_width,
        height=rendering_height,
    )
    observation_matcher, rendering_matcher, matcher_resolution, raw_confidence = result
    observation_processed = _inverse_align_corners(
        observation_matcher,
        matcher_resolution=matcher_resolution,
        processed_resolution=(observation_width, observation_height),
    )
    rendering_processed = _inverse_align_corners(
        rendering_matcher,
        matcher_resolution=matcher_resolution,
        processed_resolution=(rendering_width, rendering_height),
    )
    confidence = _normalized_confidences(
        raw_confidence,
        min_weight=float(job.get("confidence_min_weight", 0.2)),
        power=float(job.get("confidence_power", 1.5)),
    )
    matches: list[dict[str, object]] = []
    for observation_xy, rendering_xy, match_confidence in zip(
        observation_processed,
        rendering_processed,
        confidence,
        strict=True,
    ):
        if not _support_at(observation_mask, observation_xy):
            continue
        if not _support_at(rendering_validity, rendering_xy):
            continue
        matches.append(
            {
                "observation_pixel": list(
                    _grid_coordinate(observation_xy, observation_grid)
                ),
                "rendering_pixel": list(_grid_coordinate(rendering_xy, rendering_grid)),
                "confidence": float(match_confidence),
            }
        )
    payload = {
        "request": dict(request),
        "matches": matches,
        "backend": dict(_mapping(job.get("backend"), "backend")),
        "schema_version": str(job["payload_schema_version"]),
    }
    diagnostics = {
        "raw_match_count": int(len(observation_matcher)),
        "support_match_count": int(len(matches)),
        "matcher_resolution": [
            int(matcher_resolution[0]),
            int(matcher_resolution[1]),
        ],
        "coordinate_mapping": "align_corners_to_processed_grid",
    }
    return payload, diagnostics


class ResidentMatcher:
    """Own one model across sequential jobs, never retaining request images."""

    def __init__(self) -> None:
        self._key: tuple[Any, ...] | None = None
        self._torch: Any = None
        self._matcher: Any = None

    def close(self) -> None:
        self._matcher = None
        self._key = None
        if self._torch is not None:
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
            self._torch = None

    def prepare(self, job: Mapping[str, Any]) -> tuple[Any, Callable[..., Any]]:
        repo = Path(str(job["mast3r_repo"])).resolve()
        checkpoint = Path(str(job["checkpoint_path"])).resolve()
        device = str(job["device"])
        backend = _mapping(job.get("backend"), "backend")
        identity = None
        if checkpoint.is_file():
            stat = checkpoint.stat()
            identity = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        key = (
            repo,
            checkpoint,
            device,
            identity,
            job.get("checkpoint_sha256"),
            backend.get("checkpoint_sha256"),
            backend.get("checkpoint_id"),
        )
        torch, prepare_matcher, run_matches = _load_mast3r_runtime()
        if key != self._key:
            self.close()
            self._torch = torch
            self._matcher = prepare_matcher(repo, checkpoint, device)
            self._key = key
        return self._matcher, run_matches

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        return _run_job(job, self)


def _run_job(job: dict[str, Any], resident: ResidentMatcher) -> dict[str, Any]:
    request_values = job.get("requests")
    if not isinstance(request_values, list):
        raise RuntimeError("requests must be a JSON array")
    requests = tuple(
        _mapping(value, f"requests[{index}]")
        for index, value in enumerate(request_values)
    )
    artifact_root = Path(str(job["artifact_root"])).resolve()
    if not artifact_root.is_dir():
        raise FileNotFoundError(f"MASt3R artifact_root not found: {artifact_root}")
    call_chain = [
        "cog4d.adapters.mast3r._prepare_mast3r_matcher",
        "cog4d.adapters.mast3r._run_mast3r_matches",
    ]
    if not requests:
        return {
            "payloads": [],
            "items": [],
            "batch_size": 0,
            "call_chain": call_chain,
        }

    size = job.get("inference_batch_size", 1)
    if type(size) is not int or size < 1:
        raise ValueError("inference_batch_size must be a positive integer")
    matcher, run_matches = resident.prepare(job)
    options = dict(
        max_side=int(job.get("max_side", 512)),
        nn_subsample=int(job.get("nn_subsample", 4)),
        nn_block_size=int(job.get("nn_block_size", 0)),
    )
    payloads: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    cache: dict[tuple[Any, ...], np.ndarray] = {}
    for start in range(0, len(requests), size):
        batch = requests[start : start + size]
        pairs = [_load_pair(request, artifact_root, cache) for request in batch]
        if size == 1:
            results = [run_matches(*pairs[0], matcher, **options)]
        else:
            results = _adapter()._run_mast3r_batch(
                pairs, matcher, batch_size=size, **options
            )
        for request, result in zip(batch, results, strict=True):
            payload, item_diagnostics = _translate_matches(
                request, job=job, artifact_root=artifact_root, result=result
            )
            payloads.append(payload)
            diagnostics.append(item_diagnostics)
    return {
        "payloads": payloads,
        "items": diagnostics,
        "batch_size": len(payloads),
        "call_chain": call_chain,
    }


def run(job: dict[str, Any]) -> dict[str, Any]:
    resident = ResidentMatcher()
    try:
        return resident.run(job)
    finally:
        resident.close()


if __name__ == "__main__":
    common = import_module(".common" if __package__ else "common", __package__)
    sys.exit(common.worker_main(run))
