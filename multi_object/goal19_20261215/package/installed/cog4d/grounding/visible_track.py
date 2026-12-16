"""Compare fixed-scale correspondence hypotheses on independent visible points."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.geometry import robust_rigid_fit
from cog4d.grounding.models import HypothesisData, PoseState
from cog4d.grounding.visible_mask import _rim, refine_visible_pose, smooth_mask_updates

Points = NDArray[np.float64]


@dataclass(frozen=True)
class VisibleDecision:
    pose: PoseState
    # Index of a rigid refit, which can be the original candidate.
    candidate: int | None
    before: float
    after: float
    refined: bool


def _propose(
    surface: Points,
    pose: PoseState,
    points: Points,
    alternatives: dict[int, PoseState],
    *,
    seed: int = 0,
) -> VisibleDecision | None:
    """Rank candidates and test the winner on separate camera-space points.

    The caller filters out the points used in the feature fits. All hypotheses
    use the same scaled surface. An inconclusive comparison retains the input.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected camera XYZ")
    if surface.ndim != 2 or surface.shape[1] != 3 or not np.isfinite(surface).all():
        raise ValueError("expected finite scaled surface")
    cloud = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    if len(cloud) < 512 or len(surface) < 24:
        return None
    rng = np.random.default_rng(seed)
    obs = cloud[rng.permutation(len(cloud))[:4096]]
    reserve = len(obs) // 4
    valid, train = obs[:reserve], obs[reserve:]
    mesh = surface[rng.choice(len(surface), min(4096, len(surface)), replace=False)]
    radius = float(np.sqrt(np.var(mesh, axis=0).sum()))
    center = mesh.mean(axis=0)
    if radius <= 1e-12:
        return None
    tree = cKDTree(mesh)

    def loss(data: Points, state: PoseState) -> float:
        q = mesh @ state.rotation.T + state.translation
        if (
            q[:, 2].min() <= 0
            or np.linalg.norm(np.median(data, axis=0) - q.mean(0)) > 2 * radius
        ):
            return float("inf")
        err = tree.query((data - state.translation) @ state.rotation)[0]
        rim = np.abs(_rim(q) - _rim(data))
        return float(
            np.minimum(err, radius).mean() + np.median(data[:, 2]) * rim.mean()
        )

    initial = loss(train, pose)
    before = loss(valid, pose)
    if not np.isfinite(initial + before):
        return None
    best = pose
    tag = None
    merit = initial
    for index, other in sorted(alternatives.items()):
        shift = (
            other.translation
            - pose.translation
            + (other.rotation - pose.rotation) @ center
        )
        if np.linalg.norm(shift) > radius:
            continue
        value = loss(train, other)
        if value < merit and value < 0.9 * initial:
            tag, best, merit = index, other, value
    candidate = refine_visible_pose(surface, best, train, seed=seed)
    improved = candidate is not None and candidate.after < 0.98 * candidate.before
    if candidate is not None and improved:
        best = candidate.pose
    after = loss(valid, best)
    if not np.isfinite(after) or after >= 0.98 * before:
        return None
    return VisibleDecision(best, tag, before, after, improved)


@dataclass(frozen=True)
class VisibleFrame:
    """Single-view camera-space XYZ, world transform and supported matches."""

    camera_points: Points
    world_from_camera: Points
    hypotheses: tuple[HypothesisData, ...]
    seed: int


@dataclass(frozen=True)
class VisibleTrack:
    poses: dict[int, PoseState]
    proposals: dict[int, VisibleDecision]


def unmatched_points(
    points: Points,
    world_from_camera: Points,
    hypotheses: tuple[HypothesisData, ...],
    scale: float,
    *,
    seed: int,
) -> Points:
    """Reserve visible samples apart from the input correspondence endpoints."""
    from scipy.spatial import cKDTree

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected camera XYZ")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected positive finite scale")
    if world_from_camera.shape != (4, 4) or not np.isfinite(world_from_camera).all():
        raise ValueError("expected finite camera transform")
    cloud = points[np.isfinite(points).all(1) & (points[:, 2] > 0)]
    chosen = cloud[np.random.default_rng(seed).permutation(len(cloud))[:8192]]
    if hypotheses:
        features = np.vstack([h.scene_points for h in hypotheses])
        world = chosen @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
        chosen = chosen[cKDTree(features).query(world)[0] > 1e-5 * scale]
    # Preserve the original pointmap precision through projection and selection.
    return chosen[:4096]


def refine_visible_track(
    surface: Points,
    scale: float,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    *,
    huber_delta: float,
    reselect: bool = True,
) -> VisibleTrack:
    """Validate pose corrections at a fixed track scale using single-view XYZ.

    Provide a scaled canonical surface, world poses, and positive-depth
    camera samples after unmatched_points. A frame may lack visible support.
    Never fill gaps or smooth across missing pose indices. The reported losses
    are measured before smoothing. Camera rotations must be proper up to
    roundoff. All feature hypotheses must belong to the same track.
    """
    if (
        not np.isfinite(scale)
        or scale <= 0
        or not np.isfinite(huber_delta)
        or huber_delta <= 0
    ):
        raise ValueError("scale and Huber delta must be finite and positive")
    if (
        surface.ndim != 2
        or surface.shape[1] != 3
        or len(surface) < 3
        or not np.isfinite(surface).all()
    ):
        raise ValueError("expected finite scaled surface")
    if any(i < 0 for i in poses) or not set(frames).issubset(poses):
        raise ValueError("visible inputs must refer to existing pose indices")
    keys = {(h.sequence_id, h.track_uid) for f in frames.values() for h in f.hypotheses}
    if len(keys) > 1:
        raise ValueError("expected a single track")
    proposals = {}
    changes = {}
    for i, frame in frames.items():
        transform = frame.world_from_camera
        if (
            transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
        ):
            raise ValueError("invalid camera transform")
        a = transform[:3, :3]
        u, _, v = np.linalg.svd(a)
        rotation = u @ v
        if np.linalg.det(rotation) <= 0 or np.linalg.norm(rotation - a) >= 1e-4:
            raise ValueError("expected proper camera rotation")
        origin = transform[:3, 3]
        choices = {}
        if any(h.frame_index != i for h in frame.hypotheses):
            raise ValueError("hypothesis frame does not match pose index")
        if reselect:
            for h in frame.hypotheses:
                if h.candidate_index in choices:
                    raise ValueError("duplicate candidate index")
                try:
                    alt = robust_rigid_fit(
                        h.canonical_points,
                        h.scene_points,
                        h.weights,
                        scale,
                        huber_delta,
                    )
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    continue
                choices[h.candidate_index] = PoseState(
                    rotation.T @ alt.rotation, rotation.T @ (alt.translation - origin)
                )
        old = poses[i]
        camera = PoseState(
            rotation.T @ old.rotation, rotation.T @ (old.translation - origin)
        )
        proposal = _propose(
            surface, camera, frame.camera_points, choices, seed=frame.seed
        )
        if proposal is None:
            continue
        proposals[i] = proposal
        changes[i] = PoseState(
            rotation @ proposal.pose.rotation,
            rotation @ proposal.pose.translation + origin,
        )
    result = dict(poses)
    center = surface.mean(axis=0)
    for _, run in groupby(enumerate(sorted(poses)), lambda pair: pair[1] - pair[0]):
        indices = [i for _, i in run]
        if not any(i in changes for i in indices):
            continue
        adjusted = smooth_mask_updates(
            [poses[i] for i in indices], [changes.get(i) for i in indices], center
        )
        for i, pose in zip(indices, adjusted, strict=True):
            if i in changes:
                result[i] = pose
    return VisibleTrack(result, proposals)
