"""RGB pair matching using a local MASt3R checkout and its DUSt3R submodule."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image


@dataclass
class Matcher:
    model: Any
    inference_fn: Any
    fast_nn_fn: Any
    img_norm: Any
    device: str


def _prepare_mast3r_matcher(mast3r_repo: Path, ckpt_path: Path, device: str) -> Matcher:
    root = mast3r_repo.resolve()
    if root.name == "mast3r" and (root / "model.py").is_file():
        root = root.parent
    for directory in (root, root / "dust3r"):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        sys.path.insert(0, str(directory))
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    model = import_module("mast3r.model").AsymmetricMASt3R.from_pretrained(
        str(ckpt_path)
    )
    return Matcher(
        model.to(device).eval(),
        import_module("dust3r.inference").inference,
        import_module("mast3r.fast_nn").fast_reciprocal_NNs,
        import_module("dust3r.datasets.utils.transforms").ImgNorm,
        device,
    )


def _block_size(torch: Any, device: str, pairs: int) -> int:
    if pairs <= 2048**2:
        return 0
    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            free, _ = torch.cuda.mem_get_info(torch.device(device))
            budget = max(int(free * 0.12), 256 * 1024**2)
            return min(8192, 1 << ((budget // 4).bit_length() - 1) // 2)
        except (RuntimeError, ValueError, AttributeError):
            pass
    return 4096


def _scores(prediction: Any, xy: NDArray[Any]) -> NDArray[Any]:
    value = prediction.get("desc_conf", prediction.get("conf"))
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    grid = np.asarray(value).squeeze()
    if grid.ndim != 2:
        return np.full(len(xy), np.nan)
    x, y = np.clip(np.rint(xy).astype(np.int64), 0, np.array(grid.shape[::-1]) - 1).T
    return np.asarray(grid[y, x], dtype=np.float64)


_Pair = tuple[NDArray[Any], NDArray[Any]]
_Matches = tuple[NDArray[Any], NDArray[Any], tuple[int, int], NDArray[Any]]


def _match_size(
    img1: NDArray[Any], img2: NDArray[Any], max_side: int
) -> tuple[int, int]:
    if any(image.ndim != 3 or image.shape[-1] != 3 for image in (img1, img2)):
        raise ValueError("Expected two HxWx3 RGB images")
    h, w = img1.shape[:2]
    scale = min(1.0, max_side / max(h, w))

    def rounded(n: int) -> int:
        return 16 * max(1, int(round(n * scale / 16)))

    return rounded(w), rounded(h)


def _infer_chunk(
    pairs: list[_Pair],
    matcher: Matcher,
    size: tuple[int, int],
    nn_subsample: int,
    nn_block_size: int,
    torch: Any,
) -> list[_Matches]:

    def view(image: NDArray[Any], index: int) -> dict[str, Any]:
        rgb = Image.fromarray(image).resize(size, Image.Resampling.BILINEAR)
        tensor = matcher.img_norm(rgb)
        return dict(
            img=tensor.unsqueeze(0),
            true_shape=np.asarray([tensor.shape[1:]], dtype=np.int32),
            idx=index,
            instance=str(index),
        )

    views = [(view(a, 2 * i), view(b, 2 * i + 1)) for i, (a, b) in enumerate(pairs)]
    with torch.inference_mode():
        output = matcher.inference_fn(
            views, matcher.model, matcher.device, batch_size=len(views), verbose=False
        )
    predictions = output["pred1"], output["pred2"]
    if len(views) == 1:
        return [
            _match_predictions(
                *predictions, matcher, size, nn_subsample, nn_block_size, torch
            )
        ]
    if any(len(p["desc"]) != len(views) for p in predictions):
        raise ValueError("MASt3R returned an unexpected descriptor batch size")
    results = []
    for i in range(len(views)):
        first, second = (
            {k: p[k][i : i + 1] for k in ("desc", "desc_conf", "conf") if k in p}
            for p in predictions
        )
        results.append(
            _match_predictions(
                first, second, matcher, size, nn_subsample, nn_block_size, torch
            )
        )
    return results


def _match_predictions(
    first: Any,
    second: Any,
    matcher: Matcher,
    size: tuple[int, int],
    nn_subsample: int,
    nn_block_size: int,
    torch: Any,
) -> _Matches:
    a, b = (p["desc"].squeeze(0).detach() for p in (first, second))
    step = max(1, nn_subsample)
    if min(size) <= 192:
        step = min(step, 1 if min(size) <= 128 else 2)
    options = dict(device=matcher.device, subsample_or_initxy1=step)
    block = nn_block_size
    if block <= 0:
        block = _block_size(
            torch, matcher.device, a.shape[0] * a.shape[1] * b.shape[0] * b.shape[1]
        )
    if block:
        options["block_size"] = block
    # Sample the rendering first, then restore observation-first order.
    render, observation = matcher.fast_nn_fn(b, a, **options)
    xy1, xy2 = observation.astype(np.float64), render.astype(np.float64)
    return xy1, xy2, size, np.minimum(_scores(first, xy1), _scores(second, xy2))


def _run_mast3r_batch(
    pairs: list[_Pair],
    matcher: Matcher,
    *,
    batch_size: int,
    max_side: int = 512,
    nn_subsample: int = 4,
    nn_block_size: int = 0,
) -> list[_Matches]:
    """Batch equal-sized forwards and run reciprocal matching per pair in isolation."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not pairs:
        return []
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (a, b) in enumerate(pairs):
        groups.setdefault(_match_size(a, b, max_side), []).append(i)
    torch = import_module("torch")
    results: dict[int, _Matches] = {}
    for size, indices in groups.items():
        start = 0
        limit = batch_size
        while start < len(indices):
            chunk = indices[start : start + limit]
            try:
                matches = _infer_chunk(
                    [pairs[i] for i in chunk],
                    matcher,
                    size,
                    nn_subsample,
                    nn_block_size,
                    torch,
                )
            except RuntimeError as error:
                if len(chunk) == 1 or not (
                    isinstance(error, getattr(torch, "OutOfMemoryError", ()))
                    or "cuda out of memory" in str(error).lower()
                ):
                    raise
                # Release the failing frame before retrying. Keep the smaller
                # limit for subsequent chunks of this shape.
                limit = len(chunk) // 2
                continue
            results.update(zip(chunk, matches, strict=True))
            start += len(chunk)
    return [results[i] for i in range(len(pairs))]


def _run_mast3r_matches(
    img1: NDArray[Any],
    img2: NDArray[Any],
    matcher: Matcher,
    *,
    max_side: int = 512,
    nn_subsample: int = 4,
    nn_block_size: int = 0,
) -> _Matches:
    return _run_mast3r_batch(
        [(img1, img2)],
        matcher,
        batch_size=1,
        max_side=max_side,
        nn_subsample=nn_subsample,
        nn_block_size=nn_block_size,
    )[0]
