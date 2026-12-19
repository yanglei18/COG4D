"""Validate a canonical mesh adjustment after shared-scale pose fitting."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.axis_refinement import AxisRefinement, Frame, deform, refine_axes
from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.grounding.models import TrackGroundingSolution
from cog4d.grounding.visible_track import VisibleFrame


def _camera_frames(
    solution: TrackGroundingSolution,
    frames: Mapping[int, VisibleFrame],
    depth_ratio: float,
) -> Iterator[Frame]:
    for observation in solution.observations:
        index = observation.frame_index
        frame = frames.get(index)
        if frame is None:
            continue
        transform = np.asarray(frame.world_from_camera, dtype=float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("expected finite 4x4 camera transform")
        rotation = transform[:3, :3]
        pose = observation.pose
        yield (
            index,
            np.asarray(frame.camera_points, dtype=float) * depth_ratio,
            rotation.T @ pose.rotation,
            (pose.translation - transform[:3, 3]) @ rotation,
        )


def refine_canonical_mesh(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    solution: TrackGroundingSolution,
    frames: Mapping[int, VisibleFrame],
    *,
    depth_ratio: float = 1.0,
    seed: int = 0,
) -> tuple[NDArray[np.floating], AxisRefinement]:
    """Return canonical vertices and validation evidence, preserving poses and scale.

    Supply raw visible camera points excluding correspondence endpoints. The
    depth ratio applies only to these points. Use 1 for already corrected input.
    Rejected fits return the original vertices without a precision round trip.
    """
    if not solution.converged or solution.scale_mode != "shared":
        raise ValueError("axis postfit requires a converged shared-scale solution")
    if not np.isfinite(depth_ratio) or depth_ratio <= 0:
        raise ValueError("expected positive finite depth ratio")
    scale = solution.shared_scale
    surface = sample_mesh_surface(
        vertices, faces, 32768, stable_seed(seed, solution.track_uid)
    )
    fit = refine_axes(surface * scale, _camera_frames(solution, frames, depth_ratio))
    if not fit.accepted:
        return vertices, fit
    assert fit.params is not None
    return deform(vertices.astype(float) * scale, fit.params) / scale, fit
