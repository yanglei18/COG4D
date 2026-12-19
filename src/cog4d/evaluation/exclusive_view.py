"""Optional cam1 diagnostic for overlapping object references in a single frame."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import EvaluationProtocol
from cog4d.evaluation.input_view import (
    OCCLUSION_MARGIN_M,
    Camera,
    Points,
    _project,
    score_depth_supported_frame,
)


def contested_pixels(
    camera: Camera, references: Mapping[str, Points]
) -> NDArray[np.int64]:
    """Return pixel IDs supported by scene depth for two or more distinct objects."""
    if len(references) < 2:
        return np.empty(0, dtype=np.int64)
    depth = camera.depth().ravel()
    votes = []
    for reference in references.values():
        pixel, points = _project(reference, camera)
        z = depth[pixel]
        valid = (points[:, 2] >= z - OCCLUSION_MARGIN_M) & (
            points[:, 2] <= z + OCCLUSION_MARGIN_M
        )
        votes.append(np.unique(pixel[valid]))
    rays, counts = np.unique(np.concatenate(votes), return_counts=True)
    return rays[counts > 1]


def score_exclusive_frame(
    camera: Camera,
    surfaces: Mapping[str, tuple[Points, Points | None, Points | None]],
    protocol: EvaluationProtocol,
    *,
    visible_region: bool = False,
) -> dict[str, dict[str, Any]]:
    """Exclude ambiguous rays for every object on both sides before scoring.

    Pass all objects from ONE sequence and frame, including missing predictions.
    Each entry carries the reference, the fixed OA surface and the fixed SG
    surface. No pose, prediction or mask can determine the set of excluded rays.
    """
    conflicts = contested_pixels(camera, {k: v[0] for k, v in surfaces.items()})

    def filter_rays(points: Points) -> Points:
        if not len(conflicts):
            return points
        pixels, projected = _project(points, camera)
        return projected[~np.isin(pixels, conflicts)]

    rows = {}
    for oid, (reference, oa, sg) in surfaces.items():
        row = score_depth_supported_frame(
            camera,
            filter_rays(reference),
            None if oa is None else filter_rays(oa),
            None if sg is None else filter_rays(sg),
            protocol,
            visible_region=visible_region,
        )
        row["frame_contested_pixels"] = len(conflicts)
        rows[oid] = row
    return rows
