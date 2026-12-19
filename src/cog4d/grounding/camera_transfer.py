"""Transfer poses between two pointmaps predicted from the same RGB video."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame

Points = NDArray[np.float64]


def _camera(frame: VisibleFrame) -> PoseState:
    matrix = np.asarray(frame.world_from_camera, dtype=float)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("expected a homogeneous world_from_camera")
    return PoseState(matrix[:3, :3], matrix[:3, 3])


def _paired_points(source: VisibleFrame, target: VisibleFrame) -> tuple[Points, Points]:
    x = np.asarray(source.camera_points, dtype=float)
    y = np.asarray(target.camera_points, dtype=float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("expected paired camera points of shape (N, 3)")
    valid = (
        np.isfinite(x).all(axis=1)
        & np.isfinite(y).all(axis=1)
        & (x[:, 2] > 0)
        & (y[:, 2] > 0)
    )
    return x[valid], y[valid]


def transfer_track(
    scale: float,
    poses: Mapping[int, PoseState],
    source: Mapping[int, VisibleFrame],
    target: Mapping[int, VisibleFrame],
    *,
    fallback_ratio: float,
) -> tuple[float, dict[int, PoseState]]:
    """Convert initialized poses to another monocular reconstruction's units.

    Both cameras observe the same pixels at each time. Supply paired rows from
    the object's mask in identical order, before any independent filtering.
    Each supported frame votes once for the track's depth ratio. Residual point
    offsets correct translation without changing scale at occlusions. Frames
    with fewer than 256 pairs only receive the coordinate transformation.
    A background depth ratio is used if every frame lacks support.
    """
    if not all(np.isfinite(v) and v > 0 for v in (scale, fallback_ratio)):
        raise ValueError("expected positive finite scale and fallback ratio")
    if set(poses) != set(source) or set(poses) != set(target):
        raise ValueError("expected both cameras for each initialized pose")
    paired = {}
    ratios = []
    for i in poses:
        x, y = _paired_points(source[i], target[i])
        if len(x) >= 256:
            paired[i] = (x, y)
            ratios.append(float(np.median(y[:, 2] / x[:, 2])))
    ratio = float(np.median(ratios)) if ratios else fallback_ratio
    new_scale = scale * ratio
    if not np.isfinite(new_scale) or new_scale <= 0:
        raise ValueError("invalid transferred scale")

    result = {}
    for i, pose in poses.items():
        src, dst = _camera(source[i]), _camera(target[i])
        relative = dst.rotation @ src.rotation.T
        # Camera estimates come from float32 networks. Remove roundoff before
        # composing the two rotations with an already estimated object pose.
        u, _, vt = np.linalg.svd(relative)
        rotation = u @ vt
        offset = rotation @ (pose.translation - src.translation)
        shift = dst.translation + ratio * offset
        if i in paired:
            x, y = paired[i]
            shift += dst.rotation @ np.median(y - ratio * x, axis=0)
        result[i] = PoseState(rotation @ pose.rotation, shift)
    return new_scale, result
