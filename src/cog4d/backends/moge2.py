"""Optional first-frame RGB depth for fixed-camera scene decomposition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.backends.source_runtime import SourceRuntime, run_worker
from cog4d.config import BackendConfig
from cog4d.contracts import FrameRecord
from cog4d.io import sha256_file


def predict_background(
    frame: FrameRecord,
    config: BackendConfig,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    entrypoint = "MoGe/moge/model/v2.py"
    runtime = SourceRuntime.from_config(
        dict(
            name=config.name,
            source_root=config.source_root,
            source_commit=config.source_commit,
            device=config.device,
            checkpoint_path=config.checkpoint_path,
            dtype=config.dtype,
            checkpoint_sha256=config.checkpoint_sha256,
            options=config.options,
        ),
        backend_name="moge2",
        required_entrypoints=(entrypoint,),
    )
    rgb = Path(frame.rgb_path).resolve()
    with runtime.stage_workspace("moge2") as workspace:
        result = run_worker(
            runtime=runtime,
            worker_name="moge_worker",
            job={"rgb_path": str(rgb), "rgb_sha256": frame.sha256},
            workspace=workspace,
        )
        model = result["model"]
        if (
            model["model_code"] != sha256_file(runtime.source_root / entrypoint)
            or result["rgb_sha256"] != frame.sha256
            or sha256_file(rgb) != frame.sha256
        ):
            raise ValueError("MoGe-2 worker model or first RGB frame mismatch")
        path = workspace / "points.npy"
        points = np.load(path, allow_pickle=False)
        if points.dtype != np.float32 or points.shape != (frame.height, frame.width, 3):
            raise ValueError("Invalid MoGe-2 pointmap for first RGB frame")
        return points, dict(
            **model,
            checkpoint_sha256=runtime.checkpoint_sha256,
            source_commit=runtime.source_commit,
            source_dirty=runtime.source_dirty,
            source_fingerprint_sha256=runtime.source_fingerprint_sha256,
            worker_sha256=sha256_file(
                Path(__file__).parents[1] / "workers/moge_worker.py"
            ),
            pointmap_sha256=sha256_file(path),
        )
