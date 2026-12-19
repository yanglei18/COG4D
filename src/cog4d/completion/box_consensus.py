"""Conservative consensus between aligned completions of a flat rigid object."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

from cog4d.completion.consensus import Points, _points
from cog4d.completion.silhouette_box import BoxShape, box_shape


def consensus_thickness(
    anchor: Points, candidates: Sequence[Points]
) -> tuple[BoxShape, float] | None:
    """Estimate a bounded thickness correction for a box.

    Supply uniformly sampled surfaces after rigid or similarity registration
    to the anchor. Each candidate should correspond to a distinct prediction.
    Ignore absolute scale and compare thickness to the geometric mean of the
    other two spans. Require three out of four predictions to support a change
    larger than 5%, then take a half step in log space. Two isolated modes
    should not result in a thickness that neither mode supports.

    Return the anchor frame and a proposed third-axis multiplier. Check
    held-out input frames for silhouette agreement before applying it.
    """
    if len(candidates) < 4:
        return None
    box = box_shape(anchor)
    if box is None:
        return None

    axes = box.axes

    def ratio(points: Points) -> float | None:
        cloud = _points(points)
        if len(cloud) < 24 or np.linalg.matrix_rank(cloud - cloud.mean(0)) < 3:
            return None
        lo, hi = np.quantile(cloud @ axes, [0.005, 0.995], axis=0)
        span = hi - lo
        if np.min(span) <= 0:
            return None
        return float(span[2] / np.sqrt(span[0] * span[1]))

    initial = ratio(anchor)
    if initial is None:
        return None
    changes = []
    for points in candidates:
        estimate = ratio(points)
        if estimate is None:
            return None
        changes.append(np.log(estimate / initial))
    offsets = np.asarray(changes)
    shift = np.median(offsets)
    agrees = offsets * np.sign(shift) > np.log(1.05)
    if 4 * np.count_nonzero(agrees) < 3 * len(offsets):
        return None
    return box, float(np.exp(0.5 * np.clip(shift, -0.2, 0.2)))


def box_holdout_frames(
    frame_ids: Iterable[int], excluded: Iterable[int]
) -> tuple[int, ...]:
    """Take the middle ten of each 30-frame block, excluding prediction frames."""
    eligible = sorted(
        i for i in set(frame_ids).difference(excluded) if i // 10 % 3 == 1
    )
    if len(eligible) > 20:
        indices = np.linspace(0, len(eligible) - 1, 20).round().astype(int)
        return tuple(eligible[j] for j in indices)
    return tuple(eligible)


def correct_box_thickness(
    vertices: Points,
    anchor_samples: Points,
    candidates: Sequence[Points],
    heldout_iou: Callable[[Points], Mapping[int, float]],
) -> Points | None:
    """Validate a thickness proposal against paired, independent input silhouettes.

    The scorer must keep poses and masks fixed, returning one IoU per frame ID.
    Missing or inconsistent support leaves the original mesh unchanged.
    """
    proposal = consensus_thickness(anchor_samples, candidates)
    if proposal is None:
        return None
    box, factor = proposal
    # Only compare silhouettes for a supported flat cuboid. Thin sheets can
    # gain silhouette overlap by inflating depth even when the model is wrong.
    local = anchor_samples @ box.axes
    lo, hi = np.quantile(local, [0.005, 0.995], axis=0)
    dims = hi - lo
    if not (0.6 < dims[1] / dims[0] < 1.0 and 0.2 < dims[2] / dims[1] < 0.6):
        return None
    distance = np.abs(np.abs((local - (lo + hi) / 2) * 2 / dims) - 1).min(axis=1)
    if np.quantile(distance, 0.8) >= 0.15:
        return None
    updated = box.deform(vertices, np.array([1.0, 1.0, factor]))
    before = dict(heldout_iou(vertices))
    after = dict(heldout_iou(updated))
    if len(before) < 6 or before.keys() != after.keys():
        return None
    scores = np.array([(before[i], after[i]) for i in sorted(before)], dtype=float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        return None
    gain = scores[:, 1] - scores[:, 0]
    # A tie at the threshold can round upward when subtracting two IoUs.
    threshold = 0.002 + np.finfo(float).eps
    if np.mean(gain) > threshold and np.median(gain) > threshold:
        return updated
    return None
