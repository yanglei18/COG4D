"""Optional fixed-camera screen before retrying strict reference failures.

Pass one sequence and camera at a time. Include strict successes and only
failures eligible for retry. For the latter, use decision.keep as the
reference_fallback argument to select_reference. This does not create a
reference or alter strict selection. A distant, truly static second target
with an unchanging silhouette is ambiguous and may be suppressed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


class MaskSample(NamedTuple):
    frame: int
    x: float
    y: float
    pixels: int
    first_iou: float


def sample_masks(
    masks: Iterable[tuple[int, NDArray[np.bool_]]],
) -> tuple[MaskSample, ...]:
    """Stream ordered raw masks, keeping only the first as a silhouette anchor."""
    rows: list[MaskSample] = []
    anchor: NDArray[np.bool_] | None = None
    for frame, mask in masks:
        if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any():
            raise ValueError("expected nonempty 2D boolean masks")
        if anchor is None:
            anchor = mask.copy()
        if anchor.shape != mask.shape:
            raise ValueError("mask shape changed")
        y, x = np.nonzero(mask)
        iou = np.count_nonzero(mask & anchor) / np.count_nonzero(mask | anchor)
        rows.append(MaskSample(frame, float(x.mean()), float(y.mean()), len(x), iou))
    return tuple(rows)


@dataclass(frozen=True)
class MaskTrack:
    uid: str
    label: str | None
    strict: bool
    samples: tuple[MaskSample, ...]


@dataclass(frozen=True)
class ScreenDecision:
    keep: bool
    reason: str
    peer: str | None
    motion_p90: float
    area_ratio: float
    first_iou_p10: float
    short_gap_jumps: int


def screen_fallbacks(tracks: Sequence[MaskTrack]) -> dict[str, ScreenDecision]:
    """Veto only isolated, co-visible same-label duplicates with weak evidence.

    Motion and jumps use median equal-area radii. Count repeated relocation
    after short losses (one to four missing frames), not continuous motion.
    A changing silhouette protects in-place rotation even at a fixed centroid.
    Thresholds are exploratory and assume a fixed camera and dense sampling.
    """
    if len({t.uid for t in tracks}) != len(tracks):
        raise ValueError("duplicate uid")
    data = {}
    for track in tracks:
        rows = np.asarray(track.samples, dtype=float)
        if not track.samples or not np.isfinite(rows).all():
            raise ValueError("expected finite mask samples")
        frames, _, _, area, overlaps = rows.T
        if (
            np.any(frames < 0)
            or np.any(frames % 1)
            or np.any(np.diff(frames) <= 0)
            or np.any(area <= 0)
            or np.any((overlaps < 0) | (overlaps > 1))
        ):
            raise ValueError("invalid mask samples or frame order")
        xy = rows[:, 1:3]
        radius = float(np.sqrt(np.median(area) / np.pi))
        deviation = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
        motion = float(np.quantile(deviation, 0.9) / radius)
        data[track.uid] = frames, xy, radius, motion

    results = {}
    for track in tracks:
        frames, xy, radius, motion = data[track.uid]
        low, high = np.quantile([s.pixels for s in track.samples], [0.1, 0.9])
        ratio = float(high / low)
        iou = float(np.quantile([s.first_iou for s in track.samples], 0.1))
        gaps = np.diff(frames)
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        jumps = int(np.count_nonzero((gaps > 1) & (gaps <= 5) & (steps > 2 * radius)))
        reason = "strict" if track.strict else "allow_retry"
        peer = None
        if not track.strict and track.label and np.count_nonzero(gaps == 1) >= 10:
            for other in tracks:
                if not other.strict or other.label != track.label:
                    continue
                times, pos, size, movement = data[other.uid]
                _, a, b = np.intersect1d(frames, times, return_indices=True)
                if len(a) < 0.8 * len(frames) or movement < 0.1:
                    continue
                distances = np.linalg.norm(xy[a] - pos[b], axis=1)
                if np.min(distances) < 2 * (size + radius):
                    continue
                if motion < 0.05 and ratio < 1.1 and iou >= 0.9:
                    reason = "stationary_duplicate"
                elif ratio >= 4 and jumps >= max(3, 0.05 * len(steps)):
                    reason = "unstable_duplicate"
                else:
                    continue
                peer = other.uid
                break
        results[track.uid] = ScreenDecision(
            peer is None, reason, peer, motion, ratio, iou, jumps
        )
    return results
