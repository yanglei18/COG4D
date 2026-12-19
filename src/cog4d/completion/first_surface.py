"""Compare aligned completions using first hits along single-video object rays."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.consensus import Points, ShapeChoice, _points
from cog4d.evaluation.visibility import _first_hits
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame


@dataclass(frozen=True)
class TrackRays:
    """Rays in a scaled object frame. Each row of directions has camera Z = 1."""

    frames: tuple[int, ...]
    groups: NDArray[np.int64]
    rays: Points
    depth: Points
    diameter: float


def _directions(views: Points) -> NDArray[np.int64]:
    # Pick actual views in a deterministic order. A long pause in the video
    # must not give one direction more votes than the rest of the track.
    centers = [0]
    while True:
        closest = np.max(views @ views[centers].T, axis=1)
        i = int(np.argmin(closest))
        if closest[i] >= np.cos(np.deg2rad(25)):
            break
        centers.append(i)
    return np.asarray(np.argmax(views @ views[centers].T, axis=1), dtype=np.int64)


def track_rays(
    anchor: Points,
    poses: Mapping[int, PoseState],
    validation: Mapping[int, VisibleFrame],
) -> TrackRays | None:
    """Build the common ray set before inspecting any replacement mesh.

    Supply scaled canonical vertices and positive-Z camera points sampled from
    the owned foreground of a *predicted* pointmap. Exclude completion frames.
    Poses map the scaled canonical coordinates into world coordinates.
    """
    vertices = _points(anchor)
    diameter = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("Anchor must have nonzero finite extent")
    if not set(validation).issubset(poses):
        raise ValueError("Each validation frame requires a pose")
    center = (vertices.min(0) + vertices.max(0)) / 2
    frames, views, rays, depths = [], [], [], []
    for i, frame in sorted(validation.items()):
        matrix = np.asarray(frame.world_from_camera, dtype=float)
        if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError("Expected a homogeneous camera transform")
        cam = PoseState(matrix[:3, :3], matrix[:3, 3])
        xyz = np.asarray(frame.camera_points, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Expected camera points of shape (N, 3)")
        xyz = xyz[np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)]
        if len(xyz) < 512:
            continue
        indices = np.random.default_rng(frame.seed).choice(len(xyz), 512, replace=False)
        points = xyz[indices]
        state = poses[i]
        origin = (cam.translation - state.translation) @ state.rotation
        direction = origin - center
        if np.linalg.norm(direction) <= 1e-12:
            continue
        views.append(direction / np.linalg.norm(direction))
        # With unnormalised rays the intersection parameter is camera Z.
        unit_z = points / points[:, 2:]
        local = unit_z @ cam.rotation.T @ state.rotation
        rays.append(np.column_stack((np.broadcast_to(origin, local.shape), local)))
        depths.append(points[:, 2])
        frames.append(i)
    if len(frames) < 5:
        return None
    return TrackRays(
        tuple(frames),
        _directions(np.asarray(views)),
        np.vstack(rays),
        np.stack(depths),
        diameter,
    )


def first_surface_losses(
    track: TrackRays, vertices: Points, faces: NDArray[np.int64]
) -> Points:
    """Equal-ray loss per frame. Missing intersections incur the full penalty."""
    points = _points(vertices)
    tri = np.asarray(faces)
    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(points)
    ):
        raise ValueError("Invalid mesh triangles")
    hit, _ = _first_hits(points, tri, track.rays)
    z = hit.reshape(track.depth.shape)
    error = np.where(
        np.isfinite(z) & (z > 0), np.abs(z - track.depth) / track.diameter, np.inf
    )
    return np.asarray(np.minimum(error, 0.1).mean(axis=1), dtype=float)


def choose_first_surface(
    track: TrackRays, losses: Mapping[str, Points], *, anchor: str
) -> ShapeChoice:
    """Require agreement across directions before changing a whole track."""
    if anchor not in losses:
        raise ValueError("Missing anchor")
    values = {k: np.asarray(v, dtype=float) for k, v in losses.items()}
    n = len(track.frames)
    if any(
        v.shape != (n,) or not np.isfinite(v).all() or v.min() < 0
        for v in values.values()
    ):
        raise ValueError("Expected one finite nonnegative loss per frame")
    groups = [track.groups == k for k in np.unique(track.groups)]
    groups = [mask for mask in groups if mask.sum() >= 2]
    if len(groups) < 2:
        return ShapeChoice(anchor, n, {}, {}, "insufficient_directions")
    costs = {
        name: np.asarray([np.median(v[mask]) for mask in groups])
        for name, v in values.items()
    }
    medians = {k: float(np.median(v)) for k, v in costs.items()}
    wins = {k: int((v < costs[anchor]).sum()) for k, v in costs.items()}
    eligible = [
        name
        for name in costs
        if medians[name] < 0.95 * medians[anchor] and 3 * wins[name] >= 2 * len(groups)
    ]
    winner = min(eligible, default=anchor, key=lambda k: (medians[k], k))
    return ShapeChoice(
        winner, n, medians, wins, "consensus" if eligible else "retain_anchor"
    )
