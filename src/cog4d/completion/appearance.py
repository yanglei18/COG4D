"""Experimental ranking of independent completions in a single RGB video."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ViewError:
    silhouette: float
    color: float

    @property
    def loss(self) -> float:
        return 0.75 * self.silhouette + 0.25 * self.color


def view_error(
    camera_points: NDArray[np.float64],
    colors: NDArray[np.uint8],
    pixel_from_camera: NDArray[np.float64],
    image: NDArray[np.uint8],
    foreground: NDArray[np.bool_],
    *,
    cell: int = 4,
) -> ViewError:
    """Compare a colored surface to the input, with a depth buffer per cell.

    Use a column-vector projection matrix in pixel coordinates (pixel edges
    start at zero). Supply the same number of area-uniform samples per mesh.
    Compute color only on the foreground intersection. This is a selection
    cue, never an evaluation mask or a substitute for surface agreement.
    """
    xyz = camera_points
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite [N, 3] camera points")
    if colors.shape != xyz.shape or colors.dtype != np.uint8:
        raise ValueError("Expected one uint8 RGB triple per point")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB image")
    if foreground.dtype != np.bool_ or foreground.shape != image.shape[:2]:
        raise ValueError("Expected a boolean mask matching the input image")
    if cell < 1 or not np.any(foreground):
        raise ValueError("Expected positive cell size and nonempty foreground")
    k = pixel_from_camera
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.allclose(k[2], [0, 0, 1])
    ):
        raise ValueError("Expected a finite pinhole projection")
    h, w = foreground.shape
    stride = (w + cell - 1) // cell
    y, x = np.nonzero(foreground)
    truth, index = np.unique((y // cell) * stride + x // cell, return_inverse=True)
    index = index.ravel()
    rgb = image[y, x]
    sums = np.stack([np.bincount(index, weights=c) for c in rgb.T], axis=1)
    means = sums / np.bincount(index)[:, None]

    ids = np.flatnonzero(xyz[:, 2] > 1e-8)
    uv = xyz[ids] @ k[:2].T / xyz[ids, 2:3]
    inside = (uv >= 0).all(axis=1) & (uv < [w, h]).all(axis=1)
    ids = ids[inside]
    xx, yy = (uv[inside] / cell).astype(np.int64).T
    grid = yy * stride + xx
    # Sort primarily by cell and then by depth. Hidden surfaces get no vote.
    order = np.lexsort((xyz[ids, 2], grid))
    cells, front = np.unique(grid[order], return_index=True)
    overlap, a, b = np.intersect1d(
        cells, truth, assume_unique=True, return_indices=True
    )
    if not len(overlap):
        return ViewError(1.0, 1.0)
    silhouette = 1.0 - len(overlap) / (len(cells) + len(truth) - len(overlap))
    diff = colors[ids[order[front[a]]]] - means[b]
    return ViewError(silhouette, float(np.minimum(np.abs(diff) / 128.0, 1.0).mean()))


def choose_appearance(
    tracks: Mapping[str, Mapping[int, ViewError | None]],
    *,
    anchor: str,
) -> str:
    """Only replace the anchor on consistent improvement across time blocks.

    Each input uses its own fitted poses. Supply all candidates on the same
    frames outside the completion windows, using None for any missing pose.
    """
    if anchor not in tracks:
        raise ValueError("Missing anchor")
    frames = sorted(tracks[anchor])
    if any(t.keys() != tracks[anchor].keys() for t in tracks.values()):
        raise ValueError("All candidates must use identical input frames")
    if not frames:
        return anchor
    if frames[0] < 0:
        raise ValueError("Invalid frame index")
    blocks = np.asarray(frames) // 10
    groups = np.unique(blocks)
    losses: dict[str, NDArray[np.float64]] = {}
    for name, track in tracks.items():
        values = np.array(
            [v.loss if (v := track[i]) is not None else 1.0 for i in frames]
        )
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Invalid view error")
        losses[name] = np.array([np.mean(values[blocks == b]) for b in groups])
    if len(frames) < 8 or len(groups) < 3:
        return anchor
    gains = {name: losses[anchor] - loss for name, loss in losses.items()}
    eligible = [
        name
        for name, delta in gains.items()
        if np.median(delta) > 0.01 and 5 * np.count_nonzero(delta > 0) >= 3 * len(delta)
    ]
    return min(
        eligible, key=lambda name: (-np.median(gains[name]), name), default=anchor
    )
