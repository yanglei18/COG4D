"""Optional post-grounding SAM3D selection using only visible points from the input."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import CompletionTransform, CoordinateMetadata
from cog4d.correspondence.models import CoarsePlacement
from cog4d.correspondence.placement import completion_cue_to_scene_placement

Points = NDArray[np.float64]


@dataclass(frozen=True)
class ShapeChoice:
    selected: str
    frame_count: int
    median_distances: dict[str, float]
    wins: dict[str, int]
    reason: str


def rebase_vertices(
    vertices: NDArray[np.floating[Any]],
    source: CompletionTransform,
    anchor: CompletionTransform,
    coordinate: CoordinateMetadata,
) -> Points:
    """Express another completion of the same image in the original mesh frame."""

    def placement(transform: CompletionTransform) -> CoarsePlacement:
        result = completion_cue_to_scene_placement(
            transform=transform,
            canonical_coordinate=coordinate,
            reference_c2w=np.eye(4),
        )
        if result is None:
            raise ValueError("Expected a SAM3D canonical mesh")
        return result

    a, b = placement(source), placement(anchor)
    points = _points(vertices)
    camera = a.scale * (points @ np.asarray(a.rotation).T) + a.translation
    return np.asarray(
        (camera - b.translation) @ np.asarray(b.rotation) / b.scale, dtype=np.float64
    )


def _points(value: NDArray[np.floating[Any]]) -> Points:
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty points of shape (N, 3)")
    return x


def select_by_track(
    surfaces: Mapping[str, Points],
    visible_by_frame: Mapping[int, Points],
    *,
    anchor: str,
) -> ShapeChoice:
    """Select among equally sampled canonical surfaces, with a conservative fallback.

    Project owned partials back through the fixed trajectory before calling this.
    Use one-sided distances so invisible faces carry no penalty. Each frame gets
    one vote regardless of mask area. Require a 5% reduction and agreement across
    two thirds of frames. This score cannot certify the shape of hidden regions.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if anchor not in surfaces:
        raise ValueError("Missing anchor mesh")
    if len({len(v) for v in surfaces.values()}) != 1:
        raise ValueError("All surfaces must have the same sample count")
    trees = {name: cKDTree(_points(points)) for name, points in surfaces.items()}
    frames = [_points(visible_by_frame[k]) for k in sorted(visible_by_frame)]
    frames = [points for points in frames if len(points) >= 32]
    if len(frames) < 5:
        return ShapeChoice(anchor, len(frames), {}, {}, "insufficient_support")
    distances = {
        name: np.array([np.median(tree.query(x, k=1)[0]) for x in frames])
        for name, tree in trees.items()
    }
    scores = {name: float(np.median(v)) for name, v in distances.items()}
    wins = {name: int(np.sum(v < distances[anchor])) for name, v in distances.items()}
    eligible = [
        name
        for name in scores
        if scores[name] < 0.95 * scores[anchor] and 3 * wins[name] >= 2 * len(frames)
    ]
    selected = min(eligible, key=lambda name: (scores[name], name), default=anchor)
    return ShapeChoice(
        selected,
        len(frames),
        scores,
        wins,
        "consensus" if eligible else "retain_anchor",
    )
