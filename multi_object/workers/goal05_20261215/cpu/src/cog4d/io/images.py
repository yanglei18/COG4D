"""Atomic image artifacts used at external matching boundaries."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from cog4d.contracts.geometry import FileArtifact
from cog4d.io.artifacts import safe_artifact_path
from cog4d.io.contract_artifacts import file_artifact


def png_artifact(
    output_root: Path,
    relative_path: str,
    image: NDArray[np.generic],
) -> FileArtifact:
    """Persist one uint8 RGB image atomically and return its provenance."""

    value = np.asarray(image)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("PNG image must have shape [H, W, 3]")
    if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
        raise ValueError("PNG image must contain finite numeric values")
    rgb = np.asarray(np.clip(value, 0, 255), dtype=np.uint8)
    path = safe_artifact_path(output_root, relative_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    Image.fromarray(rgb, mode="RGB").save(temporary, format="PNG")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)
    return file_artifact(output_root, path, media_type="image/png")
