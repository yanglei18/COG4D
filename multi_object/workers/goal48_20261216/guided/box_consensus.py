"""Conservative consensus between aligned completions of a flat rigid object."""

from __future__ import annotations

from collections.abc import Sequence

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
    """
    if len(candidates) < 4:
        return None
    box = box_shape(anchor)
    if box is None:
        return None

    def ratio(points: Points) -> float | None:
        cloud = _points(points)
        if len(cloud) < 24:
            return None
        lo, hi = np.quantile(cloud @ box.axes, [0.005, 0.995], axis=0)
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
