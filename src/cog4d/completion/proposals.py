"""Reference proposals from frames accepted by the segmentation pass."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from statistics import median

import numpy as np
from numpy.typing import ArrayLike


def select_quartile_references(
    areas: Mapping[int, int], *, skip_short: bool = False
) -> tuple[int, ...]:
    """Maximize raw mask area in each quartile of eligible observations.

    Keep alternate ten-frame blocks starting with the first block. Split by
    observation count, giving any remainder to the earliest groups.
    """
    if any(i < 0 or area < 0 for i, area in areas.items()):
        raise ValueError("Frame indices and mask areas must be nonnegative")
    eligible = sorted(i for i in areas if i // 10 % 2 == 0)
    if len(eligible) < 4:
        if skip_short:
            return ()
        raise ValueError("At least four eligible frames are required")
    return tuple(
        int(max(group, key=areas.__getitem__)) for group in np.array_split(eligible, 4)
    )


@dataclass(frozen=True)
class ReferenceEvidence:
    frame_index: int
    area: int
    owned: int
    edge: bool
    depth: float


def reference_evidence(
    frame_index: int,
    area: int,
    edge: bool,
    owned_mask: ArrayLike,
    local_raw: ArrayLike,
) -> ReferenceEvidence:
    """Estimate median positive depth on regularly sampled owned pixels."""
    mask = np.asarray(owned_mask)
    points = np.asarray(local_raw)
    if mask.ndim != 2 or points.shape != (*mask.shape, 3):
        raise ValueError("Expected an HxW mask and matching HxWx3 point map")
    pixels = np.flatnonzero(mask)
    sampled = pixels[:: max(1, len(pixels) // 1024)]
    depths = points.reshape(-1, 3)[sampled, 2]
    valid = depths[np.isfinite(depths) & (depths > 0)]
    depth = float(np.median(valid)) if len(valid) else 0.0
    return ReferenceEvidence(frame_index, area, len(pixels), edge, depth)


def select_stable_reference(rows: Iterable[ReferenceEvidence]) -> int:
    """Rank depth-adjusted silhouettes by support within two frame indices."""
    frames = list(rows)
    depths = [row.depth for row in frames if row.depth > 0]
    if not depths:
        raise ValueError("At least one positive depth is required")
    typical = median(depths)
    metrics: dict[int, float] = {}
    for row in frames:
        if row.frame_index in metrics:
            raise ValueError("Duplicate frame index")
        if min(row.frame_index, row.area, row.owned, row.depth) < 0 or not np.isfinite(
            row.depth
        ):
            raise ValueError("Expected nonnegative frame data and finite depth")
        quality = row.owned**2 / max(1, row.area)
        scale = min(1.25, row.depth / typical)
        metrics[row.frame_index] = quality * scale**2 * (0.25 if row.edge else 1.0)

    def rank(i: int) -> tuple[float, int]:
        nearby = [metrics[j] for j in range(i - 2, i + 3) if j in metrics]
        return (metrics[i] * median(nearby)) ** 0.5, -i

    return max(metrics, key=rank)
