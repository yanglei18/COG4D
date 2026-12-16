"""Atomic PNG persistence for visualization products."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from cog4d.io.images import png_artifact
from cog4d.visualization.models import ImageRecord


def save_image(
    output_root: Path,
    relative_path: str,
    image: Image.Image,
    *,
    kind: str,
    frame_id: str | None = None,
    track_uid: str | None = None,
    candidate_index: int | None = None,
) -> ImageRecord:
    rgb = image.convert("RGB")
    artifact = png_artifact(output_root, relative_path, np.asarray(rgb))
    path = output_root / artifact.path
    return ImageRecord(
        kind=kind,
        path=artifact.path,
        sha256=artifact.sha256,
        byte_count=path.stat().st_size,
        width=rgb.width,
        height=rgb.height,
        frame_id=frame_id,
        track_uid=track_uid,
        candidate_index=candidate_index,
    )
