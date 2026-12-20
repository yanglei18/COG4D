"""Optional translation refinement after single-camera silhouette scale fitting."""

from collections.abc import Mapping

import numpy as np

from cog4d.grounding.geometry import rotate_points
from cog4d.grounding.models import PoseState, TrackGroundingSolution
from cog4d.grounding.silhouette_scale import _AXES, Points
from cog4d.grounding.visible_track import VisibleFrame


def _locate(points: Points, shape: Points, initial: Points) -> tuple[Points, float]:
    """Estimate the sample centroid in camera coordinates, with fixed shape."""
    v = points[np.isfinite(points).all(1) & (points[:, 2] > 0)][:4096]
    fallback = (initial, 0.1)
    radius = np.median(np.linalg.norm(shape, axis=1))
    if len(v) < 256 or radius <= 1e-12:
        return fallback
    lo, hi = np.quantile((v[:, :2] / v[:, 2:]) @ _AXES, [0.005, 0.995], axis=0)
    if np.min(hi - lo) <= 1e-10:
        return fallback
    z = shape[:, 2:]
    projected = shape[:, :2] @ _AXES
    left = np.quantile(projected - lo * z, 0.005, axis=0)
    right = np.quantile(projected - hi * z, 0.995, axis=0)
    front = np.quantile(v[:, 2], 0.1)
    if front < 0.72 * np.median(v[:, 2]):
        front = np.quantile(v[:, 2], 0.25)
    depth = front - np.quantile(z, 0.035)
    xy = _AXES @ ((lo + hi) * depth - left - right) / len(lo)
    rim = np.r_[xy, depth]
    center = 0.5 * (rim + initial)
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    tree = cKDTree(v)
    for _ in range(6):
        p = shape + center
        if p[:, 2].min() <= 1e-6:
            return fallback
        # Nearest surface sample in each angular cell. Keep keys collision free.
        cells = np.floor(p[:, :2] / p[:, 2:] * (24 * center[2] / radius))
        if not np.isfinite(cells).all() or np.max(np.abs(cells)) > 500000:
            return fallback
        grid = cells.astype(np.int64)
        order = np.argsort(p[:, 2])
        keys = grid[:, 0] * 1000003 + grid[:, 1]
        visible = p[order[np.unique(keys[order], return_index=True)[1]]]
        dist, dst = tree.query(visible)
        reverse, src = cKDTree(visible).query(v)
        offsets = []
        for diff, lengths in ((v[dst] - visible, dist), (v - visible[src], reverse)):
            width = max(np.median(lengths), radius * 0.08)
            weights = 1 / (1 + (lengths / width) ** 2)
            offsets.append(np.average(diff, axis=0, weights=weights))
        dense = center + np.mean(offsets, axis=0)
        estimates = np.array([dense, rim, initial])
        errors = np.linalg.norm(estimates - center, axis=1) / (0.35 * radius)
        votes = np.array([4.0, 2.0, 1.0]) / (1 + errors**2)
        center = np.average(estimates, axis=0, weights=votes)
    return center, float(1 / (1 + (np.median(reverse) / (0.25 * radius)) ** 2))


def _smooth(
    centers: Points,
    indices: list[int],
    confidence: Points,
    motion_weight: float = 4.0,
) -> Points:
    """Robustly penalize changes of velocity, in units per frame index."""
    if len(indices) < 3:
        return centers
    gaps = np.diff(indices)
    velocity = np.diff(np.eye(len(indices)), axis=0) / gaps[:, None]
    change = np.diff(velocity, axis=0)
    delta = max(1e-5, np.median(np.linalg.norm(change @ centers, axis=1)))
    estimate = centers
    for _ in range(8):
        data = confidence / np.hypot(
            1, np.linalg.norm(estimate - centers, axis=1) / delta
        )
        motion = motion_weight / np.hypot(
            1, np.linalg.norm(change @ estimate, axis=1) / delta
        )
        system = np.diag(data) + change.T @ (motion[:, None] * change)
        estimate = np.linalg.solve(system, data[:, None] * centers)
    return estimate


def smooth_pose_centers(
    surface: Points,
    scale: float,
    poses: Mapping[int, PoseState],
    *,
    confidence: Mapping[int, float] | None = None,
    motion_weight: float = 4.0,
) -> dict[int, PoseState]:
    """Smooth a rigid object's center in scene coordinates at supported frames.

    This postprocess needs one canonical surface sample and one shared scale.
    The sample mean defines the center. It can lie far from the mesh origin,
    so the rotation-dependent offset is restored separately in each frame.
    Frame indices measure time in uniform video ticks. Gaps remain gaps.
    Confidence, if supplied, gives a positive data weight per observation.
    Motion weight sets the velocity-change penalty. Zero preserves raw poses.
    """
    surface = np.asarray(surface, dtype=np.float64)
    if (
        surface.ndim != 2
        or surface.shape[1] != 3
        or not len(surface)
        or not np.isfinite(surface).all()
    ):
        raise ValueError("expected finite canonical surface points [N, 3]")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected a positive shared scale")
    if not np.isfinite(motion_weight) or motion_weight < 0:
        raise ValueError("expected a finite non-negative motion weight")
    if confidence is not None and confidence.keys() != poses.keys():
        raise ValueError("confidence must cover exactly the supported frames")
    if any(not isinstance(i, (int, np.integer)) or i < 0 for i in poses):
        raise ValueError("expected non-negative frame indices")
    indices = sorted(poses)
    weights = np.array(
        [confidence[i] if confidence is not None else 1.0 for i in indices],
        dtype=np.float64,
    )
    if not np.isfinite(weights).all() or np.any(weights <= 0) or np.any(weights > 1):
        raise ValueError("confidence must be in (0, 1]")
    if len(indices) < 3 or motion_weight == 0:
        return {i: poses[i] for i in indices}
    scaled = scale * surface
    offsets = np.stack(
        [rotate_points(scaled, poses[i].rotation).mean(0) for i in indices]
    )
    centers = offsets + np.stack([poses[i].translation for i in indices])
    result = _smooth(centers, indices, weights, motion_weight)
    return {
        i: PoseState(poses[i].rotation, t)
        for i, t in zip(indices, result - offsets, strict=True)
    }


def refine_silhouette_centers(
    surface: Points,
    frames: Mapping[int, VisibleFrame],
    solution: TrackGroundingSolution,
    *,
    smooth: bool = True,
) -> dict[int, PoseState]:
    """Refine translations of a converged solve_with_silhouette_scale result.

    Pass the same 4096 samples, camera frames and candidates used by the solve.
    Returned poses are keyed by supported frame index and use the original
    shared scale. Call separately for each single-frame solve for the frame-wise
    control. Pass smooth=False to measure the visible fit before smoothing.
    Weak views retain the initial center as a low-confidence input to that step.
    Solver diagnostics still describe the original poses. Requires SciPy for
    visible nearest-neighbor fits.
    """
    result, _ = fit_silhouette_centers(surface, frames, solution, smooth=smooth)
    return result


def fit_silhouette_centers(
    surface: Points,
    frames: Mapping[int, VisibleFrame],
    solution: TrackGroundingSolution,
    *,
    smooth: bool = True,
) -> tuple[dict[int, PoseState], dict[int, float]]:
    """Return the poses and their pre-smoothing visible-surface data weights.

    The second mapping can supply confidence to smooth_pose_centers for an
    alternative pose estimate on the same track and the same frame indices.
    The weights depend only on the camera samples and initial shape placement.
    """
    if not solution.converged or solution.scale_mode != "shared":
        raise ValueError("expected a converged shared-scale solution")
    surface = np.asarray(surface, dtype=np.float64)
    if surface.shape != (4096, 3) or not np.isfinite(surface).all():
        raise ValueError("expected 4096 finite canonical surface samples")
    centers, offsets, weights, indices = [], [], [], []
    for obs in solution.observations:
        index = obs.frame_index
        frame = frames.get(index)
        if frame is None or not any(
            h.frame_index == index
            and h.frame_id == obs.frame_id
            and h.sequence_id == solution.sequence_id
            and h.track_uid == solution.track_uid
            and h.candidate_index == obs.selected_candidate_index
            and h.hypothesis_sha256 == obs.hypothesis_sha256
            for h in frame.hypotheses
        ):
            raise ValueError(f"missing selected candidate for frame {index}")
        camera = np.asarray(frame.world_from_camera, dtype=np.float64)
        if camera.shape != (4, 4) or not np.allclose(camera[3], [0, 0, 0, 1]):
            raise ValueError("expected a homogeneous world_from_camera")
        rotation, origin = camera[:3, :3], camera[:3, 3]
        PoseState(rotation, origin)  # Validate without changing array strides.
        points = np.asarray(frame.camera_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("expected camera XYZ with shape [N, 3]")
        shape = rotate_points(solution.shared_scale * surface, obs.pose.rotation)
        offset = shape.mean(0)
        center, weight = _locate(
            points,
            rotate_points(shape - offset, rotation.T),
            rotate_points(obs.pose.translation + offset - origin, rotation.T),
        )
        centers.append(rotate_points(center, rotation) + origin)
        offsets.append(offset)
        weights.append(weight)
        indices.append(index)
    fitted = np.asarray(centers)
    if smooth:
        fitted = _smooth(fitted, indices, np.asarray(weights))
    result = {
        obs.frame_index: PoseState(obs.pose.rotation, t)
        for obs, t in zip(
            solution.observations, fitted - np.asarray(offsets), strict=True
        )
    }
    return result, dict(zip(indices, weights, strict=True))
