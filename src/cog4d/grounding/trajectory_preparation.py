"""Prepare a shared-scale trajectory from source matches and paired pointmaps."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.full_config import GroundingConfig
from cog4d.grounding.camera_transfer import transfer_track
from cog4d.grounding.depth_consensus import correct_depth
from cog4d.grounding.mixed_refinement import refine_mixed_track
from cog4d.grounding.models import HypothesisData, PoseState, TrackGroundingSolution
from cog4d.grounding.optimizer import solve_track_grounding
from cog4d.grounding.trajectory_scene import TrajectoryInput
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.io.artifacts import sha256_file
from cog4d.io.mesh import read_ascii_mesh_ply

Points = NDArray[np.float64]


def paired_support(
    source: Points,
    target: Points,
    source_world: Points,
    hypotheses: tuple[HypothesisData, ...],
    scale: float,
    *,
    seed: int,
) -> tuple[Points, Points]:
    """Hold out the same foreground pixels in both reconstructions.

    The three input arrays are already indexed by the same mask. Exclude
    MASt3R endpoints in the original world coordinates before selecting the
    dense samples. Do not project the raw pointmap through a second camera.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if (
        source.ndim != 2
        or source.shape[1] != 3
        or source.shape != target.shape
        or source.shape != source_world.shape
    ):
        raise ValueError("expected aligned source, target and world points [N, 3]")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected a positive finite source scale")
    valid = np.isfinite(source).all(1) & np.isfinite(target).all(1)
    valid &= (source[:, 2] > 0) & (target[:, 2] > 0) & np.isfinite(source_world).all(1)
    indices = np.random.default_rng(seed).permutation(np.flatnonzero(valid))[:8192]
    if hypotheses:
        endpoints = np.vstack([h.scene_points for h in hypotheses])
        distances = cKDTree(endpoints).query(source_world[indices])[0]
        indices = indices[distances > 1e-5 * scale]
    chosen = indices[:4096]
    return source[chosen].astype(float), target[chosen].astype(float)


@dataclass(frozen=True, slots=True)
class MatchedTrack:
    """A successful match batch bound to the exact mesh rendered for this track."""

    sequence_id: str
    track_uid: str
    mesh_sha256: str
    source_frames: Mapping[int, VisibleFrame]
    target_frames: Mapping[int, VisibleFrame]


def prepare_matched_trajectory(
    mesh: Path,
    batches: Iterable[MatchedTrack],
    config: GroundingConfig,
    *,
    sequence_id: str,
    track_uid: str,
    fallback_ratio: float,
    depth_factor: float,
    seed: int = 0,
    rays: Mapping[int, Points] | None = None,
) -> TrajectoryInput | None:
    """Select by identity and current PLY digest irrespective of batch order.

    Supply batches from a single run. If the geometry changes, re-render and
    re-match the new mesh first. Never fall back to stale correspondences.
    """
    if not sequence_id or not track_uid:
        raise ValueError("expected sequence and track identifiers")
    digest = sha256_file(mesh)
    matched = [
        b
        for b in batches
        if (b.sequence_id, b.track_uid, b.mesh_sha256)
        == (sequence_id, track_uid, digest)
    ]
    if not matched:
        raise ValueError("no matches for the current mesh and track")
    if len(matched) != 1:
        raise ValueError("ambiguous matching batches for the current mesh and track")
    batch = matched[0]
    if any(
        (h.sequence_id, h.track_uid) != (sequence_id, track_uid)
        for f in batch.source_frames.values()
        for h in f.hypotheses
    ):
        raise ValueError("candidate identity does not match the requested track")
    v, f, _ = read_ascii_mesh_ply(mesh)
    return prepare_trajectory(
        v.astype(float),
        f,
        batch.source_frames,
        batch.target_frames,
        config,
        fallback_ratio=fallback_ratio,
        depth_factor=depth_factor,
        seed=seed,
        rays=rays,
    )


def _collect(frames: Mapping[int, VisibleFrame]) -> tuple[HypothesisData, ...]:
    """Validate identity before filtering low-support candidates."""
    hypotheses: list[HypothesisData] = []
    names: set[str] = set()
    hashes: set[str] = set()
    for i in sorted(frames):
        group = frames[i].hypotheses
        if not group:
            continue
        first = group[0]
        if first.frame_id in names:
            raise ValueError("duplicate frame ID across source indices")
        names.add(first.frame_id)
        if hypotheses and first.timestamp_seconds <= hypotheses[-1].timestamp_seconds:
            raise ValueError("source observation timestamps must increase")
        candidates: set[int] = set()
        for h in group:
            if (
                h.frame_index != i
                or h.frame_id != first.frame_id
                or h.timestamp_seconds != first.timestamp_seconds
                or h.observation_confidence != first.observation_confidence
            ):
                raise ValueError("inconsistent source observation identity")
            if h.candidate_index in candidates or h.hypothesis_sha256 in hashes:
                raise ValueError("duplicate candidate or hypothesis digest")
            candidates.add(h.candidate_index)
            hashes.add(h.hypothesis_sha256)
            req = h.render_request
            if req is not None and (
                req.sequence_id,
                req.track_uid,
                req.frame_id,
                req.frame_index,
                req.candidate_index,
            ) != (h.sequence_id, h.track_uid, h.frame_id, i, h.candidate_index):
                raise ValueError("render request identity does not match hypothesis")
            hypotheses.append(h)
    if len({(h.sequence_id, h.track_uid) for h in hypotheses}) > 1:
        raise ValueError("expected one sequence and one track")
    return tuple(hypotheses)


def prepare_trajectory(
    vertices: Points,
    faces: NDArray[np.int64],
    source_frames: Mapping[int, VisibleFrame],
    target_frames: Mapping[int, VisibleFrame],
    config: GroundingConfig,
    *,
    fallback_ratio: float,
    depth_factor: float,
    seed: int = 0,
    rays: Mapping[int, Points] | None = None,
) -> TrajectoryInput | None:
    """Solve in source units, then transfer, depth-correct and refit neighbors.

    Corresponding rows of the two camera point arrays must refer to identical
    pixels. Only the source supplies hypotheses. Their endpoints stay in the
    original coordinate system for later re-selection. Unsolved observations
    and their contours are omitted. A failed sparse solve returns None.
    """
    if config.scale_mode != "shared" or config.uses_dense_support:
        raise ValueError("expected sparse shared-scale grounding")
    if not all(np.isfinite(x) and x > 0 for x in (fallback_ratio, depth_factor)):
        raise ValueError("expected positive finite transfer and depth factors")
    if any(
        not isinstance(i, (int, np.integer)) or i < 0
        for frames in (source_frames, target_frames)
        for i in frames
    ):
        raise ValueError("expected nonnegative frame indices")
    if any(frame.hypotheses for frame in target_frames.values()):
        raise ValueError("target frames must not supply hypotheses")
    hypotheses = _collect(source_frames)
    if not hypotheses:
        return None
    try:
        solution = solve_track_grounding(hypotheses, config)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None
    if not solution.converged:
        return None

    return prepare_solved_trajectory(
        vertices, faces, source_frames, target_frames, solution,
        fallback_ratio=fallback_ratio, depth_factor=depth_factor, seed=seed, rays=rays,
    )


def prepare_solved_trajectory(
    vertices: Points,
    faces: NDArray[np.int64],
    source_frames: Mapping[int, VisibleFrame],
    target_frames: Mapping[int, VisibleFrame],
    solution: TrackGroundingSolution,
    *,
    fallback_ratio: float,
    depth_factor: float,
    seed: int = 0,
    rays: Mapping[int, Points] | None = None,
) -> TrajectoryInput:
    """Reuse an existing sparse fit only with its own source observations."""
    matches = {
        (h.frame_index, h.hypothesis_sha256, h.sequence_id, h.track_uid)
        for h in _collect(source_frames)
    }
    if not solution.converged or solution.scale_mode != "shared" or any(
        (o.frame_index, o.hypothesis_sha256, solution.sequence_id, solution.track_uid)
        not in matches
        for o in solution.observations
    ):
        raise ValueError("sparse fit and trajectory support disagree")
    initial = {o.frame_index: o.pose for o in solution.observations}
    if not initial.keys() <= target_frames.keys():
        raise ValueError("missing target camera for a solved frame")
    source = {i: source_frames[i] for i in initial}
    frames = {
        i: replace(target_frames[i], hypotheses=source[i].hypotheses) for i in initial
    }
    scale, transferred = transfer_track(
        solution.shared_scale, initial, source, frames, fallback_ratio=fallback_ratio
    )
    scales: dict[int, float] = {}
    poses = {}
    for i, pose in transferred.items():
        scales[i], translation = correct_depth(
            scale, pose.translation, frames[i].world_from_camera[:3, 3], depth_factor
        )
        poses[i] = PoseState(pose.rotation, translation)
    surface = sample_mesh_surface(
        vertices, faces, 8192, stable_seed(seed, solution.track_uid)
    )
    fit = refine_mixed_track(
        surface, scales, poses, frames, depth_factor=depth_factor, neighbor_refit=True
    )
    return TrajectoryInput(
        vertices=vertices,
        faces=faces,
        shared_scale=fit.shared_scale if fit else scale * depth_factor,
        poses=fit.poses if fit else poses,
        frames=frames,
        source_cameras={i: frame.world_from_camera for i, frame in source.items()},
        source_scales=dict.fromkeys(initial, solution.shared_scale),
        depth_factor=depth_factor,
        rays={i: rays[i] for i in initial if rays is not None and i in rays},
    )
