"""Dispatch an evaluator-only geometry job with an explicit random seed."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
from common import worker_main


def run(job: dict[str, Any]) -> dict[str, Any]:
    import torch

    backend = job["reference_backend"]
    if backend not in ("pi3", "pi3x", "vggt_omega"):
        raise ValueError(f"unsupported reference backend: {backend}")
    seed = job["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if backend in ("pi3", "pi3x"):
        from pi3x_worker import run as infer

        if job.get("model_family", backend) != backend:
            raise ValueError("model_family must match reference backend")
        job = dict(job, model_family=backend)
    else:
        from vggt_omega_worker import run as infer
    result = infer(job)
    result["reference_backend"] = backend
    result["seed"] = seed
    result["environment"] = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
    }
    return result


if __name__ == "__main__":
    raise SystemExit(worker_main(run))
