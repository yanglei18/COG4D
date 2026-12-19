"""Experimental scale estimate from the projected extent in a single RGB stream."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from cog4d.full_config import GroundingConfig
from cog4d.grounding.completion_scale import restrict_scale
from cog4d.grounding.geometry import robust_similarity_fit, rotate_points
from cog4d.grounding.models import HypothesisData, PoseState, TrackGroundingSolution
from cog4d.grounding.optimizer import (
    _initialize_assignments,
    _refine_track,
    _validate_and_group,
)
from cog4d.grounding.visible_track import VisibleFrame

Points = NDArray[np.float64]
_ANGLES = np.arange(16) * np.pi / 16
_AXES = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])


def silhouette_scale(points: Points, rotated: Points) -> float | None:
    """Estimate scene units per canonical unit for a single camera.

    Supply masked, predicted camera XYZ and an area sample of the canonical
    mesh rotated into the camera axes. Both use positive Z for forward.
    A pair of opposite silhouette rays gives two tangent planes through the
    camera. Subtracting their support equations cancels lateral translation
    and yields center depth per unit scale. Compare front depths to recover
    scale. Quantiles approximate the two tangencies and reject edge noise.
    """
    points = np.asarray(points, dtype=np.float64)
    rotated = np.asarray(rotated, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected camera XYZ with shape [N, 3]")
    if (
        rotated.ndim != 2
        or rotated.shape[1] != 3
        or len(rotated) < 3
        or not np.isfinite(rotated).all()
    ):
        raise ValueError("expected finite rotated surface points")
    valid = points[np.isfinite(points).all(1) & (points[:, 2] > 0)]
    if len(valid) < 256:
        return None
    ray = valid[:4096, :2] / valid[:4096, 2:]
    lo, hi = np.quantile(ray @ _AXES, [0.005, 0.995], axis=0)
    width = hi - lo
    if np.min(width) <= 1e-10:
        return None
    q = rotated - rotated.mean(0)
    z = q[:, 2:]
    model = q[:, :2] @ _AXES
    far = np.quantile(model - hi * z, 0.995, axis=0)
    near = np.quantile(model - lo * z, 0.005, axis=0)
    center_depth = (far - near) / width
    front = center_depth + np.quantile(z, 0.035)
    usable = np.isfinite(front) & (front > 1e-10)
    if usable.sum() < 9:
        return None
    depth = np.quantile(valid[:, 2], 0.1)
    if depth < 0.72 * np.median(valid[:, 2]):
        depth = np.quantile(valid[:, 2], 0.25)
    factor = float(depth / np.median(front[usable]))
    return factor if np.isfinite(factor) and factor > 0 else None


def solve_with_silhouette_scale(
    surface: Points,
    frames: Mapping[int, VisibleFrame],
    config: GroundingConfig,
) -> TrackGroundingSolution:
    """Freeze one input-only size estimate before direct pose refinement.

    Use the same 4096 area samples throughout a track. The camera points,
    camera translations and scene endpoints must share scene units. Exclude
    matched pixels from the visible samples. Supply all supported candidates
    in each frame. To run the frame-wise control, pass one frame per call.

    A partial mask can underestimate size. Each supported frame votes once
    and the median resists a minority of truncated views. With no usable
    silhouettes use the median initial correspondence scale. Unsupported
    frames acquire no pose. As in the direct solver, check converged before
    using the result.
    """
    if (
        config.scale_mode != "shared"
        or config.selection_algorithm != "direct_current_state_argmin_v1"
    ):
        raise ValueError("requires shared scale and direct_current_state_argmin_v1")
    surface = np.asarray(surface, dtype=np.float64)
    if surface.shape != (4096, 3) or not np.isfinite(surface).all():
        raise ValueError("expected 4096 finite canonical surface samples")
    hypotheses: list[HypothesisData] = []
    for index, frame in frames.items():
        if any(h.frame_index != index for h in frame.hypotheses):
            raise ValueError("candidate belongs to a different frame")
        hypotheses.extend(frame.hypotheses)
    grouped = _validate_and_group(tuple(hypotheses), config.min_correspondences)
    eligible, selected, initial = _initialize_assignments(grouped, config)
    votes = []
    for index, h in selected.items():
        frame = frames[index]
        camera = np.asarray(frame.world_from_camera, dtype=np.float64)
        if camera.shape != (4, 4) or not np.allclose(camera[3], [0, 0, 0, 1]):
            raise ValueError("expected a homogeneous world_from_camera")
        cam = PoseState(camera[:3, :3], camera[:3, 3])
        _, pose = robust_similarity_fit(
            h.canonical_points, h.scene_points, h.weights, config.huber_delta
        )
        rotated = rotate_points(rotate_points(surface, pose.rotation), cam.rotation.T)
        vote = silhouette_scale(frame.camera_points, rotated)
        if vote is not None:
            votes.append(vote)
    scale = float(
        np.clip(np.median(votes or initial), config.scale_min, config.scale_max)
    )
    return _refine_track(eligible, selected, scale, restrict_scale(config, scale), None)
