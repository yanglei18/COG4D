"""Run MoGe-2 once on the first input image in a separate model process."""

from __future__ import annotations

import hashlib
import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

if __package__:
    from .common import worker_main
else:
    from common import worker_main


def predict_rgb(
    rgb: Path,
    checkpoint: Path,
    *,
    device: str = "cuda:0",
    expected_module: Path | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    import torch
    from moge.model.v2 import MoGeModel
    from PIL import Image

    from cog4d.grounding.static_fusion import backproject_depth

    module = Path(inspect.getfile(MoGeModel)).resolve()
    if expected_module is not None and module != expected_module.resolve():
        raise RuntimeError("MoGe-2 imported from outside the declared checkout")
    with Image.open(rgb) as frame:
        image = np.array(frame.convert("RGB"))
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(0)
        model = MoGeModel.from_pretrained(checkpoint).eval().to(device)
        x = torch.from_numpy(image).permute(2, 0, 1).float().to(device) / 255
        result = model.infer(
            x, force_projection=False, apply_mask=False, use_fp16=False
        )
        points = backproject_depth(
            result["depth"].float().cpu().numpy(),
            result["intrinsics"].float().cpu().numpy(),
        )
    return points, {
        "model": "MoGe-2",
        "model_code": hashlib.sha256(module.read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else None,
        "seed": 0,
    }


def run(job: dict[str, Any]) -> dict[str, Any]:
    rgb = Path(job["rgb_path"])
    if hashlib.sha256(rgb.read_bytes()).hexdigest() != job["rgb_sha256"]:
        raise ValueError("First RGB input changed before MoGe-2 inference")
    points, meta = predict_rgb(
        rgb,
        Path(job["checkpoint_path"]),
        device=job["device"],
        expected_module=Path(job["source_root"]) / "MoGe/moge/model/v2.py",
    )
    np.save(Path(job["workspace"]) / "points.npy", points, allow_pickle=False)
    return {"model": meta, "rgb_sha256": job["rgb_sha256"]}


if __name__ == "__main__":
    sys.exit(worker_main(run))
