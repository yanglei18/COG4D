"""State-conditioned candidate selection and track-level joint grounding."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from cog4d.full_config import GroundingConfig
from cog4d.grounding.geometry import (
    huber_cost,
    huber_weights,
    residuals,
    robust_rigid_fit,
    robust_similarity_fit,
    rotate_points,
    rotation_distance,
    rotation_exp,
    rotation_log,
    smooth_pose_sequence,
    trajectory_cost,
)
from cog4d.grounding.models import (
    GroundingObservationSolution,
    HypothesisData,
    PoseState,
    TrackGroundingSolution,
)
from cog4d.grounding.path_selection import select_trajectory_conditioned

_EPSILON = 1e-12
_LINE_SEARCH_STEPS = (1.0, 0.5, 0.25, 0.125, 0.0625)
ScaleState = float | NDArray[np.float64]


def _scale_at(scale: ScaleState, position: int) -> float:
    return float(scale[position]) if isinstance(scale, np.ndarray) else scale


def solve_track_grounding(
    hypotheses: tuple[HypothesisData, ...],
    config: GroundingConfig,
    *,
    trace: list[dict[str, object]] | None = None,
) -> TrackGroundingSolution:
    """Jointly select one candidate per frame and refine one track state.

    Candidate assignments are conditioned on the current shared scale and
    temporally regularized pose trajectory. The selected correspondences then
    update the shared scale and all frame poses together. These two steps
    alternate until the assignment and continuous state converge.
    If supplied, ``trace`` receives detached JSON-compatible state snapshots.
    """

    grouped = _validate_and_group(hypotheses, config.min_correspondences)
    grouped, selected, scales = _initialize_assignments(grouped, config)
    frame_indices = tuple(sorted(grouped))
    shared_scale: ScaleState = _weighted_median(
        np.asarray(scales, dtype=np.float64),
        np.asarray(
            [selected[index].observation_confidence for index in frame_indices],
            dtype=np.float64,
        ),
    )
    shared_scale = float(np.clip(shared_scale, config.scale_min, config.scale_max))
    if config.scale_mode == "per_observation":
        shared_scale = np.full(len(frame_indices), shared_scale, dtype=np.float64)
    elif config.selection_algorithm == "direct_robust_scale_v1":
        grouped, selected = _temper_scale_outliers(
            grouped, selected, scales, shared_scale
        )
    if (
        config.selection_algorithm != "direct_motion_seed_v2"
        or not config.reassign_hypotheses
        or len(frame_indices) < 3
        or isinstance(shared_scale, np.ndarray)
        or max(config.temporal_translation_weight, config.temporal_rotation_weight) == 0
        or all(len(items) == 1 for items in grouped.values())
    ):
        return _refine_track(grouped, selected, shared_scale, config, trace)

    # Keep the direct solution intact. The alternative must improve the same
    # track objective without trading geometric fit for a smoother trajectory.
    direct_trace: list[dict[str, object]] | None = [] if trace is not None else None
    direct = _refine_track(grouped, selected, shared_scale, config, direct_trace)
    motion_trace: list[dict[str, object]] | None = [] if trace is not None else None
    try:
        seed = _motion_seed(grouped, frame_indices, shared_scale, config)
        if all(seed[i] is selected[i] for i in frame_indices):
            if trace is not None and direct_trace is not None:
                trace.extend(direct_trace)
            return direct
        motion = _refine_track(grouped, seed, shared_scale, config, motion_trace)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        # A candidate unused in the direct path may be singular at fixed scale.
        if trace is not None and direct_trace is not None:
            direct_trace[0]["seed_comparison"] = {
                "accepted": "direct",
                "motion_error": str(error),
            }
            trace.extend(direct_trace)
        return direct

    direct_data = _solution_data_cost(direct, grouped, config)
    motion_data = _solution_data_cost(motion, grouped, config)
    use_motion = (
        motion.converged
        and motion.objective_history[-1] + _EPSILON < direct.objective_history[-1]
        and motion_data <= direct_data
    )
    if trace is not None:
        accepted_trace = motion_trace if use_motion else direct_trace
        assert accepted_trace is not None
        accepted_trace[0]["seed_comparison"] = {
            "accepted": "motion" if use_motion else "direct",
            "direct_cost": direct.objective_history[-1],
            "motion_cost": motion.objective_history[-1],
            "motion_converged": motion.converged,
            "direct_data": direct_data,
            "motion_data": motion_data,
        }
        trace.extend(accepted_trace)
    return motion if use_motion else direct


def _solution_data_cost(
    solution: TrackGroundingSolution,
    grouped: dict[int, tuple[HypothesisData, ...]],
    config: GroundingConfig,
) -> float:
    selected = {
        obs.frame_index: next(
            h for h in grouped[obs.frame_index]
            if h.candidate_index == obs.selected_candidate_index
        )
        for obs in solution.observations
    }
    return _objective(
        selected,
        tuple(selected),
        solution.shared_scale,
        tuple(obs.pose for obs in solution.observations),
        replace(config, temporal_translation_weight=0.0, temporal_rotation_weight=0.0),
    )


def _motion_seed(
    grouped: dict[int, tuple[HypothesisData, ...]],
    frame_indices: tuple[int, ...],
    scale: float,
    config: GroundingConfig,
) -> dict[int, HypothesisData]:
    """Minimum-cost path over fixed-scale pose proposals, before refinement.

    States are pairs of candidates. Each extension adds one geometric term
    and exactly one velocity-change term, using the actual observation times.
    Paths are sorted by candidate ID so equal costs resolve deterministically.
    """
    candidates = [grouped[i] for i in frame_indices]
    poses: list[list[PoseState]] = []
    costs: list[list[float]] = []
    for frame in candidates:
        poses.append([])
        costs.append([])
        for h in frame:
            pose = robust_rigid_fit(
                h.canonical_points, h.scene_points, h.weights, scale, config.huber_delta
            )
            poses[-1].append(pose)
            distances = residuals(h.canonical_points, h.scene_points, scale, pose)
            costs[-1].append(
                h.observation_confidence
                * _normalized_huber(distances, h.weights, config.huber_delta)
            )

    times = np.asarray([frame[0].timestamp_seconds for frame in candidates])
    pairs = {
        (a, b): left + right
        for a, left in enumerate(costs[0])
        for b, right in enumerate(costs[1])
    }
    parents: list[dict[tuple[int, int], int]] = []
    for t in range(2, len(candidates)):
        best: dict[tuple[int, int], tuple[float, int]] = {}
        for (a, b), previous in pairs.items():
            for c, data in enumerate(costs[t]):
                temporal = trajectory_cost(
                    (poses[t - 2][a], poses[t - 1][b], poses[t][c]),
                    times[t - 2 : t + 1],
                    config.temporal_translation_weight,
                    config.temporal_rotation_weight,
                    config.temporal_translation_delta,
                    config.temporal_rotation_delta,
                )
                proposal = (previous + data + temporal, a)
                if (b, c) not in best or proposal < best[b, c]:
                    best[b, c] = proposal
        pairs = {key: value[0] for key, value in best.items()}
        parents.append({key: value[1] for key, value in best.items()})
    b, c = min(pairs, key=lambda pair: (pairs[pair], pair))
    path = [c, b]
    for parent in reversed(parents):
        path.append(parent[path[-1], path[-2]])
    return {
        i: grouped[i][k] for i, k in zip(frame_indices, reversed(path), strict=True)
    }


def _refine_track(
    grouped: dict[int, tuple[HypothesisData, ...]],
    selected: dict[int, HypothesisData],
    shared_scale: ScaleState,
    config: GroundingConfig,
    trace: list[dict[str, object]] | None,
) -> TrackGroundingSolution:
    frame_indices = tuple(sorted(grouped))
    poses = _refine_poses(selected, shared_scale, config, frame_indices)

    objective_history: list[float] = []
    previous_assignments: tuple[int, ...] | None = None
    converged = False
    completed_iterations = 0
    current_objective = _objective(
        selected,
        frame_indices,
        shared_scale,
        poses,
        config,
    )
    if trace is not None:
        trace.append(
            {
                "event": "initial",
                "iteration": 0,
                **_trace_snapshot(selected, frame_indices, shared_scale, poses, config),
            }
        )
    for iteration in range(config.max_iterations):
        if not config.reassign_hypotheses:
            updated_selected = selected
        elif config.selection_algorithm == "trajectory_conditioned_viterbi_v1":
            updated_selected = select_trajectory_conditioned(
                grouped=grouped,
                frame_indices=frame_indices,
                scale=shared_scale,
                poses=poses,
                config=config,
            )
        else:
            updated_selected = _select_state_conditioned(
                grouped=grouped,
                frame_indices=frame_indices,
                scale=shared_scale,
                poses=poses,
                config=config,
            )
        if trace is not None:
            trace.append(
                {
                    "event": "hypothesis_selection",
                    "iteration": iteration + 1,
                    "reassignment_enabled": config.reassign_hypotheses,
                    **_trace_snapshot(
                        updated_selected, frame_indices, shared_scale, poses, config
                    ),
                }
            )
        line_search: dict[str, object] | None = {} if trace is not None else None
        updated_scale, updated_poses = _joint_state_update(
            updated_selected,
            frame_indices,
            shared_scale,
            poses,
            config,
            trace_details=line_search,
        )
        if trace is not None:
            trace.append(
                {
                    "event": "continuous_update",
                    "iteration": iteration + 1,
                    "attempt": "selected_hypotheses",
                    "line_search": line_search,
                    **_trace_snapshot(
                        updated_selected,
                        frame_indices,
                        updated_scale,
                        updated_poses,
                        config,
                    ),
                }
            )
        objective = _objective(
            updated_selected,
            frame_indices,
            updated_scale,
            updated_poses,
            config,
        )
        fallback_triggered = objective > current_objective
        if fallback_triggered:
            updated_selected = selected
            line_search = {} if trace is not None else None
            updated_scale, updated_poses = _joint_state_update(
                selected,
                frame_indices,
                shared_scale,
                poses,
                config,
                trace_details=line_search,
            )
            if trace is not None:
                trace.append(
                    {
                        "event": "continuous_update",
                        "iteration": iteration + 1,
                        "attempt": "previous_hypotheses",
                        "line_search": line_search,
                        **_trace_snapshot(
                            updated_selected,
                            frame_indices,
                            updated_scale,
                            updated_poses,
                            config,
                        ),
                    }
                )
            objective = _objective(
                updated_selected,
                frame_indices,
                updated_scale,
                updated_poses,
                config,
            )
        outer_rejected = objective > current_objective
        if outer_rejected:
            updated_scale = shared_scale
            updated_poses = poses
            objective = current_objective
        objective_history.append(objective)
        assignments = tuple(
            updated_selected[index].candidate_index for index in frame_indices
        )
        state_change = _state_change(
            shared_scale,
            poses,
            updated_scale,
            updated_poses,
        )
        if trace is not None:
            trace.append(
                {
                    "event": "accepted_iteration",
                    "iteration": iteration + 1,
                    "fallback_triggered": fallback_triggered,
                    "outer_rejected": outer_rejected,
                    "previous_objective": current_objective,
                    "state_change": state_change,
                    "converged": assignments == previous_assignments
                    and state_change <= config.convergence_tolerance,
                    **_trace_snapshot(
                        updated_selected,
                        frame_indices,
                        updated_scale,
                        updated_poses,
                        config,
                    ),
                }
            )
        completed_iterations = iteration + 1
        selected = updated_selected
        shared_scale = updated_scale
        poses = updated_poses
        current_objective = objective
        if (
            assignments == previous_assignments
            and state_change <= config.convergence_tolerance
        ):
            converged = True
            break
        previous_assignments = assignments

    observations = tuple(
        _observation_solution(
            selected[frame_index],
            _scale_at(shared_scale, position),
            poses[position],
            config,
        )
        for position, frame_index in enumerate(frame_indices)
    )
    first = observations[0]
    matching = selected[first.frame_index]
    return TrackGroundingSolution(
        sequence_id=matching.sequence_id,
        track_uid=matching.track_uid,
        shared_scale=float(np.median(shared_scale)),
        observations=observations,
        objective_history=tuple(objective_history),
        iterations=completed_iterations,
        converged=converged,
        scale_mode=config.scale_mode,
    )


def _validate_and_group(
    hypotheses: tuple[HypothesisData, ...], min_correspondences: int
) -> dict[int, tuple[HypothesisData, ...]]:
    if not hypotheses:
        raise ValueError("track grounding requires correspondence hypotheses")
    sequence_ids = {item.sequence_id for item in hypotheses}
    track_uids = {item.track_uid for item in hypotheses}
    if len(sequence_ids) != 1 or len(track_uids) != 1:
        raise ValueError("all hypotheses must describe one sequence and one track")
    grouped_lists: dict[int, list[HypothesisData]] = defaultdict(list)
    identities: set[tuple[int, int]] = set()
    for item in hypotheses:
        if len(item.canonical_points) < min_correspondences:
            continue
        identity = (item.frame_index, item.candidate_index)
        if identity in identities:
            raise ValueError("candidate identity must be unique within a track")
        identities.add(identity)
        grouped_lists[item.frame_index].append(item)
    if not grouped_lists:
        raise ValueError("no hypothesis satisfies min_correspondences")
    grouped: dict[int, tuple[HypothesisData, ...]] = {}
    for frame_index, items in grouped_lists.items():
        frame_ids = {item.frame_id for item in items}
        if len(frame_ids) != 1:
            raise ValueError("one frame index cannot map to multiple frame IDs")
        timestamps = {float(item.timestamp_seconds) for item in items}
        if len(timestamps) != 1:
            raise ValueError("candidate timestamps must agree within one observation")
        confidences = {item.observation_confidence for item in items}
        if len(confidences) != 1:
            raise ValueError(
                "candidate observation confidence must be fixed within one observation"
            )
        grouped[frame_index] = tuple(
            sorted(items, key=lambda item: item.candidate_index)
        )
    ordered_timestamps = np.asarray(
        [float(grouped[index][0].timestamp_seconds) for index in sorted(grouped)],
        dtype=np.float64,
    )
    if len(ordered_timestamps) > 1 and np.any(np.diff(ordered_timestamps) <= 0.0):
        raise ValueError("track observation timestamps must be strictly increasing")
    return grouped


def _initialize_assignments(
    grouped: dict[int, tuple[HypothesisData, ...]],
    config: GroundingConfig,
) -> tuple[
    dict[int, tuple[HypothesisData, ...]],
    dict[int, HypothesisData],
    list[float],
]:
    eligible: dict[int, tuple[HypothesisData, ...]] = {}
    selected: dict[int, HypothesisData] = {}
    scales: list[float] = []
    for frame_index in sorted(grouped):
        candidates: list[tuple[float, float, HypothesisData]] = []
        for hypothesis in grouped[frame_index]:
            fit = _initial_candidate_fit(hypothesis, config)
            if fit is None:
                continue
            cost, scale = fit
            candidates.append((cost, scale, hypothesis))
        if not candidates:
            continue
        eligible[frame_index] = tuple(
            item[2]
            for item in sorted(candidates, key=lambda item: item[2].candidate_index)
        )
        _, scale, hypothesis = min(
            candidates, key=lambda item: (item[0], item[2].candidate_index)
        )
        selected[frame_index] = hypothesis
        scales.append(float(np.clip(scale, config.scale_min, config.scale_max)))
    if not eligible:
        raise ValueError("no observation has a numerically valid Sim(3) candidate")
    return eligible, selected, scales


def _temper_scale_outliers(
    grouped: dict[int, tuple[HypothesisData, ...]],
    selected: dict[int, HypothesisData],
    scales: list[float],
    center: float,
) -> tuple[dict[int, tuple[HypothesisData, ...]], dict[int, HypothesisData]]:
    """Reduce the leverage of frames whose initial scale conflicts with the track.

    Use the Huber influence function on log-scale deviations. Freeze the weight
    across all candidates and iterations so a switch cannot lower its own cost
    by changing the observation confidence. Keep every supported observation.
    """
    if len(selected) < 3:
        return grouped, selected
    errors = np.abs(np.log(np.asarray(scales) / center))
    # Normal-consistent MAD about the shared initialization. The 1% floor
    # avoids a singular weight when several fits agree to machine precision.
    threshold = 1.345 * max(1.4826 * float(np.median(errors)), 0.01)
    if not np.any(errors > threshold):
        return grouped, selected
    result, initial = grouped.copy(), selected.copy()
    for frame, error in zip(sorted(selected), errors, strict=True):
        if error <= threshold:
            continue
        old = selected[frame]
        confidence = old.observation_confidence * float(threshold / error)
        result[frame] = tuple(
            replace(h, observation_confidence=confidence) for h in grouped[frame]
        )
        initial[frame] = next(
            h for h in result[frame] if h.candidate_index == old.candidate_index
        )
    return result, initial


def _initial_candidate_fit(
    hypothesis: HypothesisData,
    config: GroundingConfig,
) -> tuple[float, float] | None:
    """Fit one initialization candidate without invalidating sibling candidates."""

    try:
        scale, pose = robust_similarity_fit(
            hypothesis.canonical_points,
            hypothesis.scene_points,
            hypothesis.weights,
            config.huber_delta,
        )
        values = residuals(
            hypothesis.canonical_points,
            hypothesis.scene_points,
            scale,
            pose,
        )
        cost = _normalized_huber(values, hypothesis.weights, config.huber_delta)
    except (FloatingPointError, ValueError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(scale) or not np.isfinite(cost):
        return None
    return cost, scale


def _select_state_conditioned(
    *,
    grouped: dict[int, tuple[HypothesisData, ...]],
    frame_indices: tuple[int, ...],
    scale: ScaleState,
    poses: tuple[PoseState, ...],
    config: GroundingConfig,
) -> dict[int, HypothesisData]:
    selected: dict[int, HypothesisData] = {}
    for position, frame_index in enumerate(frame_indices):
        state_pose = poses[position]
        evaluations: list[tuple[float, HypothesisData]] = []
        for hypothesis in grouped[frame_index]:
            values = residuals(
                hypothesis.canonical_points,
                hypothesis.scene_points,
                _scale_at(scale, position),
                state_pose,
            )
            geometric = _normalized_huber(
                values, hypothesis.weights, config.huber_delta
            )
            evaluations.append((geometric, hypothesis))
        best = min(
            evaluations,
            key=lambda item: (item[0], item[1].candidate_index),
        )
        selected[frame_index] = best[1]
    return selected


def _joint_state_update(
    selected: dict[int, HypothesisData],
    frame_indices: tuple[int, ...],
    current_scale: ScaleState,
    current_poses: tuple[PoseState, ...],
    config: GroundingConfig,
    *,
    trace_details: dict[str, object] | None = None,
) -> tuple[ScaleState, tuple[PoseState, ...]]:
    raw_poses = _refine_poses(
        selected, current_scale, config, frame_indices, smooth=False
    )
    proposed_scale: ScaleState
    if isinstance(current_scale, np.ndarray):
        proposed_scale = np.asarray(
            [
                _shared_scale_update(
                    selected,
                    (frame_index,),
                    (raw_poses[position],),
                    float(current_scale[position]),
                    config,
                )
                for position, frame_index in enumerate(frame_indices)
            ],
            dtype=np.float64,
        )
    else:
        proposed_scale = _shared_scale_update(
            selected, frame_indices, raw_poses, current_scale, config
        )
    proposed_poses = _refine_poses(selected, proposed_scale, config, frame_indices)
    best_scale = current_scale
    best_poses = current_poses
    best_objective = _objective(
        selected, frame_indices, current_scale, current_poses, config
    )
    if trace_details is not None:
        trace_details["raw_proposal"] = _trace_snapshot(
            selected, frame_indices, proposed_scale, proposed_poses, config
        )
        trace_details["starting_objective"] = best_objective
    step_records: list[dict[str, object]] = []
    accepted_step = 0.0
    for step in _LINE_SEARCH_STEPS:
        scale = current_scale + step * (proposed_scale - current_scale)
        poses = tuple(
            _interpolate_pose(current, proposed, step)
            for current, proposed in zip(current_poses, proposed_poses, strict=True)
        )
        objective = _objective(selected, frame_indices, scale, poses, config)
        if trace_details is not None:
            step_records.append(
                {
                    "step": step,
                    "objective": objective,
                    "improved_best": objective < best_objective,
                }
            )
        if objective < best_objective:
            best_scale = scale
            best_poses = poses
            best_objective = objective
            accepted_step = step
    if trace_details is not None:
        trace_details["steps"] = step_records
        trace_details["accepted_step"] = accepted_step
        trace_details["accepted_objective"] = best_objective
    return best_scale, best_poses


def _refine_poses(
    selected: dict[int, HypothesisData],
    scale: ScaleState,
    config: GroundingConfig,
    frame_indices: tuple[int, ...],
    *,
    smooth: bool = True,
) -> tuple[PoseState, ...]:
    raw: list[PoseState] = []
    confidence: list[float] = []
    for position, frame_index in enumerate(frame_indices):
        hypothesis = selected[frame_index]
        pose = robust_rigid_fit(
            hypothesis.canonical_points,
            hypothesis.scene_points,
            hypothesis.weights,
            _scale_at(scale, position),
            config.huber_delta,
        )
        values = residuals(
            hypothesis.canonical_points,
            hypothesis.scene_points,
            _scale_at(scale, position),
            pose,
        )
        inlier_ratio = float(np.mean(values <= config.inlier_threshold))
        raw.append(pose)
        confidence.append(
            max(hypothesis.observation_confidence * inlier_ratio, _EPSILON)
        )
    if not smooth:
        return tuple(raw)
    weights = np.asarray(confidence, dtype=np.float64)
    weights /= max(float(np.mean(weights)), _EPSILON)
    return smooth_pose_sequence(
        tuple(raw),
        _timestamps(selected, frame_indices),
        weights,
        config.temporal_translation_weight,
        config.temporal_rotation_weight,
        config.temporal_translation_delta,
        config.temporal_rotation_delta,
    )


def _shared_scale_update(
    selected: dict[int, HypothesisData],
    frame_indices: tuple[int, ...],
    poses: tuple[PoseState, ...],
    current_scale: float,
    config: GroundingConfig,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for position, frame_index in enumerate(frame_indices):
        hypothesis = selected[frame_index]
        pose = poses[position]
        values = residuals(
            hypothesis.canonical_points,
            hypothesis.scene_points,
            current_scale,
            pose,
        )
        weights = hypothesis.weights * huber_weights(values, config.huber_delta)
        total = max(float(np.sum(weights)), _EPSILON)
        normalized = weights / total
        canonical_center = np.sum(
            hypothesis.canonical_points * normalized[:, None], axis=0
        )
        scene_center = np.sum(hypothesis.scene_points * normalized[:, None], axis=0)
        canonical_centered = hypothesis.canonical_points - canonical_center
        scene_centered = hypothesis.scene_points - scene_center
        rotated = rotate_points(canonical_centered, pose.rotation)
        alpha = hypothesis.observation_confidence
        numerator += alpha * float(
            np.sum(normalized * np.sum(rotated * scene_centered, axis=1))
        )
        denominator += float(
            alpha
            * np.sum(
                normalized * np.sum(canonical_centered * canonical_centered, axis=1)
            )
        )
    if denominator <= _EPSILON:
        return current_scale
    return float(np.clip(numerator / denominator, config.scale_min, config.scale_max))


def _objective(
    selected: dict[int, HypothesisData],
    frame_indices: tuple[int, ...],
    scale: ScaleState,
    poses: tuple[PoseState, ...],
    config: GroundingConfig,
) -> float:
    geometric = 0.0
    for position, frame_index in enumerate(frame_indices):
        hypothesis = selected[frame_index]
        values = residuals(
            hypothesis.canonical_points,
            hypothesis.scene_points,
            _scale_at(scale, position),
            poses[position],
        )
        geometric += hypothesis.observation_confidence * _normalized_huber(
            values, hypothesis.weights, config.huber_delta
        )
    temporal = trajectory_cost(
        poses,
        _timestamps(selected, frame_indices),
        config.temporal_translation_weight,
        config.temporal_rotation_weight,
        config.temporal_translation_delta,
        config.temporal_rotation_delta,
    )
    return geometric + temporal


def _trace_snapshot(
    selected: dict[int, HypothesisData],
    frame_indices: tuple[int, ...],
    scale: ScaleState,
    poses: tuple[PoseState, ...],
    config: GroundingConfig,
) -> dict[str, object]:
    """Copy state for diagnostics without exposing mutable solver arrays."""

    timestamps = _timestamps(selected, frame_indices)
    translation = trajectory_cost(
        poses,
        timestamps,
        config.temporal_translation_weight,
        0.0,
        config.temporal_translation_delta,
        config.temporal_rotation_delta,
    )
    rotation = trajectory_cost(
        poses,
        timestamps,
        0.0,
        config.temporal_rotation_weight,
        config.temporal_translation_delta,
        config.temporal_rotation_delta,
    )
    data = _objective(
        selected,
        frame_indices,
        scale,
        poses,
        replace(config, temporal_translation_weight=0.0, temporal_rotation_weight=0.0),
    )
    return {
        "sequence_id": selected[frame_indices[0]].sequence_id,
        "track_uid": selected[frame_indices[0]].track_uid,
        "scale_mode": config.scale_mode,
        "scale": scale.tolist() if isinstance(scale, np.ndarray) else float(scale),
        "objective_terms": {
            "total": _objective(selected, frame_indices, scale, poses, config),
            "data": data,
            "temporal": translation + rotation,
            "translation": translation,
            "rotation": rotation,
        },
        "observations": [
            {
                "frame_id": selected[index].frame_id,
                "frame_index": index,
                "timestamp_seconds": float(selected[index].timestamp_seconds),
                "candidate_index": selected[index].candidate_index,
                "hypothesis_sha256": selected[index].hypothesis_sha256,
                "scale": _scale_at(scale, position),
                "rotation": poses[position].rotation.tolist(),
                "translation": poses[position].translation.tolist(),
            }
            for position, index in enumerate(frame_indices)
        ],
    }


def _normalized_huber(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    delta: float,
) -> float:
    return float(
        np.sum(weights * huber_cost(values, delta))
        / (float(np.sum(weights)) + _EPSILON)
    )


def _observation_solution(
    hypothesis: HypothesisData,
    scale: float,
    pose: PoseState,
    config: GroundingConfig,
) -> GroundingObservationSolution:
    values = residuals(
        hypothesis.canonical_points,
        hypothesis.scene_points,
        scale,
        pose,
    )
    inliers = values <= config.inlier_threshold
    weighted_residual = float(
        np.sum(hypothesis.weights * values)
        / max(float(np.sum(hypothesis.weights)), _EPSILON)
    )
    inlier_ratio = float(np.mean(inliers))
    confidence = float(
        np.clip(
            inlier_ratio * np.exp(-weighted_residual / config.huber_delta),
            0.0,
            1.0,
        )
    )
    return GroundingObservationSolution(
        frame_id=hypothesis.frame_id,
        frame_index=hypothesis.frame_index,
        timestamp_seconds=float(hypothesis.timestamp_seconds),
        selected_candidate_index=hypothesis.candidate_index,
        pose=pose,
        support_count=len(values),
        inlier_count=int(np.count_nonzero(inliers)),
        residual=weighted_residual,
        confidence=confidence,
        hypothesis_sha256=hypothesis.hypothesis_sha256,
        scale=scale if config.scale_mode == "per_observation" else None,
    )


def _state_change(
    old_scale: ScaleState,
    old_poses: tuple[PoseState, ...],
    new_scale: ScaleState,
    new_poses: tuple[PoseState, ...],
) -> float:
    scale_change = float(
        np.max(np.abs(new_scale - old_scale) / np.maximum(np.abs(old_scale), _EPSILON))
    )
    pose_change = max(
        (
            float(np.linalg.norm(new.translation - old.translation))
            + rotation_distance(old.rotation, new.rotation)
            for old, new in zip(old_poses, new_poses, strict=True)
        ),
        default=0.0,
    )
    return max(scale_change, pose_change)


def _interpolate_pose(
    current: PoseState, proposed: PoseState, step: float
) -> PoseState:
    relative = proposed.rotation @ current.rotation.T
    rotation = rotation_exp(step * rotation_log(relative)) @ current.rotation
    translation = current.translation + step * (
        proposed.translation - current.translation
    )
    return PoseState(rotation=rotation, translation=translation)


def _weighted_median(
    values: NDArray[np.float64], weights: NDArray[np.float64]
) -> float:
    order = np.argsort(values)
    ordered_values = values[order]
    ordered_weights = weights[order]
    threshold = 0.5 * float(np.sum(ordered_weights))
    index = int(np.searchsorted(np.cumsum(ordered_weights), threshold, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


def _timestamps(
    selected: dict[int, HypothesisData], frame_indices: tuple[int, ...]
) -> NDArray[np.float64]:
    return np.asarray(
        [float(selected[index].timestamp_seconds) for index in frame_indices],
        dtype=np.float64,
    )
