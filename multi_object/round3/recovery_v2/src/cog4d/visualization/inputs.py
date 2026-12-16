"""Hash-checked loading of external visualization inputs."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from cog4d.io.artifacts import sha256_file
from cog4d.visualization.artifacts import (
    VisualizationSource,
    VisualizationSourceError,
)


def load_external_rgb(source: VisualizationSource, frame_index: int) -> Image.Image:
    frame = source.sequence.frames[frame_index]
    path = Path(frame.rgb_path).expanduser().resolve()
    if not path.is_file():
        raise VisualizationSourceError(
            f"missing RGB input for frame {frame.frame_id}: {path}"
        )
    if sha256_file(path) != frame.sha256:
        raise VisualizationSourceError(
            f"RGB input hash mismatch for frame {frame.frame_id}: {path}"
        )
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
    except (OSError, ValueError) as error:
        raise VisualizationSourceError(
            f"invalid RGB input for frame {frame.frame_id}: {error}"
        ) from error
    if rgb.size != (frame.width, frame.height):
        raise VisualizationSourceError(
            f"RGB size mismatch for frame {frame.frame_id}: {rgb.size}"
        )
    return rgb
