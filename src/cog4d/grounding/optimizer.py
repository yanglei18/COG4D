"""State-conditioned candidate selection and track-level joint grounding."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import replace
from math import sqrt

import numpy as np
from numpy.typing import NDArray

from cog4d.full_config import GroundingConfig
from cog4d.grounding.completion_scale import (
    bidirectional_scale,
    reference_scale,
    restrict_scale,
)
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
from cog4d.grounding.joint_step import joint_proposal
from cog4d.grounding.mixed_refinement import refine_centroids, refine_mixed_track
from cog4d.grounding.models import (
    GroundingObservationSolution,
    HypothesisData,
    PoseState,
    TrackGroundingSolution,
)
from cog4d.grounding.path_selection import select_trajectory_conditioned
from cog4d.grounding.visible_track import VisibleFrame

_EPSILON = 1e-12
_LINE_SEARCH_STEPS = (1.0, 0.5, 0.25, 0.125, 0.0625)
ScaleState = float | NDArray[np.float64]
DenseSupport = Callable[
    [tuple[int, ...], float], tuple[NDArray[np.float64], dict[int, VisibleFrame]]
]


def _scale_at(scale: ScaleState, position: int) -> float:
    return float(scale[position]) if isinstance(scale, np.ndarray) else scale


def solve_track_grounding(
    hypotheses: tuple[HypothesisData, ...],
    config: GroundingConfig,
    *,
    trace: list[dict[str, object]] | None = None,
    dense_support: DenseSupport | None = None,
    surface_center: NDArray[np.float64] | None = None,
    camera_origins: Mapping[str, NDArray[np.float64]] | None = None,
) -> TrackGroundingSolution:
    """Jointly select one candidate per frame and refine one track state.

    Candidate assignments are conditioned on the current shared scale and
    temporally regularized pose trajectory. The selected correspondences then
    update the shared scale and all frame poses together. These two steps
    alternate until the assignment and continuous state converge.
    The optional RMS variant estimates scale once from the individual fits
    and holds it fixed during assignment and pose refinement.
    The completion-seeded variant starts from the common rendering scale
    and allows the same unrestricted updates as the direct solver.
    The balanced variant then refits at the geometric mean of the two scales.
    The support variant also discounts observations with few effective pairs.
    The axis variant adjusts translation after both passes for tracks with
    near-linear support, using the canonical surface centroid in mesh units.
    The lateral variant needs world-space camera origins keyed by frame ID.
    Its returned iteration count and history refer to the final pass.
    The dense variant requests visible points only after convergence. History
    and iterations describe the sparse solve. The trace includes a separate
    event for the optional dense fit.
    """

    grouped = _validate_and_group(hypotheses, config.min_correspondences)
    if config.uses_completion_seed:
        dense = config.uses_dense_support
        if dense and dense_support is None:
            raise ValueError("dense refinement requires single-camera support")
        requests = {
            h.hypothesis_sha256: h.render_request
            for h in hypotheses
            if h.render_request is not None
        }
        prior = reference_scale(hypotheses, requests)
        scale = float(np.clip(prior, config.scale_min, config.scale_max))
        grouped, selected, _ = _initialize_assignments(grouped, config)
        if config.selection_algorithm == "direct_completion_interval_v1":
            target = bidirectional_scale(selected, scale, config)
            start = len(trace) if trace is not None else 0
            result = _refine_track(
                grouped, selected, target, restrict_scale(config, target), trace
            )
            if trace is not None:
                trace[start]["scale_estimation"] = {
                    "render": scale,
                    "target": target,
                    "method": "bidirectional",
                }
            return result
        axis = config.uses_axis_correction
        lateral = config.selection_algorithm == "direct_completion_lateral_v1"
        if lateral:
            for frame_id in {h.frame_id for h in hypotheses}:
                origin = camera_origins.get(frame_id) if camera_origins else None
                if (
                    origin is None
                    or origin.shape != (3,)
                    or not np.isfinite(origin).all()
                ):
                    raise ValueError(f"Missing or invalid camera origin for {frame_id}")
        if axis and (
            surface_center is None
            or surface_center.shape != (3,)
            or not np.isfinite(surface_center).all()
        ):
            raise ValueError("Axis recovery requires a finite canonical surface center")
        weighted = axis or config.selection_algorithm == "direct_completion_support_v1"
        if weighted:
            grouped, selected = _weight_by_support(grouped, selected)
        if weighted or config.selection_algorithm == "direct_completion_balanced_v1":
            # Free fits may shrink the entire track after a few local switches.
            # Restart from the original assignments with equal log-scale weights.
            first_trace: list[dict[str, object]] | None = (
                [] if trace is not None else None
            )
            free = _refine_track(grouped, selected, scale, config, first_trace)
            if not free.converged:
                if trace is not None and first_trace is not None:
                    trace.extend(first_trace)
                return free
            product = scale * free.shared_scale
            target = (
                sqrt(product)
                if 0.0 < product < float("inf")
                else sqrt(scale) * sqrt(free.shared_scale)
            )
            target = min(max(target, config.scale_min), config.scale_max)
            locked = restrict_scale(config, target)
            start = len(trace) if trace is not None else 0
            restart = float(np.clip(prior, locked.scale_min, locked.scale_max))
            result = _refine_track(grouped, selected, restart, locked, trace)
            if trace is not None:
                trace[start]["scale_estimation"] = {
                    "render": scale,
                    "free": free.shared_scale,
                    "iterations": free.iterations,
                    "target": target,
                }
            if axis and result.converged:
                assert surface_center is not None
                return _correct_weak_axis(
                    result,
                    hypotheses,
                    surface_center,
                    config,
                    trace,
                    camera_origins if lateral else None,
                )
            return result
        result = _refine_track(grouped, selected, scale, config, trace)
        if not dense or not result.converged or dense_support is None:
            return result
        return _dense_update(result, hypotheses, config, scale, dense_support, trace)
    grouped, selected, scales = _initialize_assignments(grouped, config)
    frame_indices = tuple(sorted(grouped))
    if config.selection_algorithm == "direct_rms_scale_v1":
        fixed = _track_rms_scale(grouped, selected, scales, config)
        return _refine_track(grouped, selected, fixed, config, trace)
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
            # A rejected proposal also leaves the state unchanged. Record it
            # separately from a small accepted step for replay diagnostics.
            assert line_search is not None
            trace.append(
                {
                    "event": "accepted_iteration",
                    "iteration": iteration + 1,
                    "no_descent_step": (
                        outer_rejected or line_search["accepted_step"] == 0
                    ),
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


def _track_rms_scale(
    grouped: dict[int, tuple[HypothesisData, ...]],
    selected: dict[int, HypothesisData],
    scales: list[float],
    config: GroundingConfig,
) -> float:
    """Estimate a single scale from the spread of corresponding point sets.

    A least-squares fit multiplies the ratio of centered RMS radii by
    the correlation of the rotated pairs. Noisy localization can lower
    that correlation even if both radii are reliable. Use the radii of
    the same robustly weighted pairs, with one vote per supported frame.
    """
    direct = replace(config, selection_algorithm="direct_current_state_argmin_v1")
    estimates: list[float] = []
    for i, initial in zip(sorted(grouped), scales, strict=True):
        one = _refine_track({i: grouped[i]}, {i: selected[i]}, initial, direct, None)
        observation = one.observations[0]
        h = next(
            item
            for item in grouped[i]
            if item.candidate_index == observation.selected_candidate_index
        )
        x, y = h.canonical_points, h.scene_points
        errors = residuals(x, y, one.shared_scale, observation.pose)
        weights = h.weights * huber_weights(errors, config.huber_delta)
        weights = weights / weights.sum()
        source = float(weights @ np.sum((x - weights @ x) ** 2, axis=1))
        target = float(weights @ np.sum((y - weights @ y) ** 2, axis=1))
        if source > 0 and target > 0:
            ratio = float(np.sqrt(target / source))
            if np.isfinite(ratio):
                estimates.append(ratio)
    if not estimates:
        raise ValueError("No finite RMS scale from the supported correspondences")
    return float(np.clip(np.median(estimates), config.scale_min, config.scale_max))


def _weight_by_support(
    grouped: dict[int, tuple[HypothesisData, ...]],
    selected: dict[int, HypothesisData],
) -> tuple[dict[int, tuple[HypothesisData, ...]], dict[int, HypothesisData]]:
    """Freeze one reliability per observation for both stages of the solve.

    Overlapping rendered views reuse image points, so take the largest
    effective sample size among valid candidates instead of summing views.
    A switch must not change the weight assigned to the whole frame.
    """
    def effective_count(h: HypothesisData) -> float:
        weights = h.weights / h.weights.max()
        return float(weights.sum() ** 2 / (weights @ weights))

    counts = {i: max(map(effective_count, batch)) for i, batch in grouped.items()}
    reference = float(np.quantile(list(counts.values()), 0.75))
    result, initial = grouped.copy(), selected.copy()
    for i, count in counts.items():
        if count >= reference:
            continue
        confidence = selected[i].observation_confidence * (count / reference)
        confidence = max(confidence, float(np.nextafter(0.0, 1.0)))
        result[i] = tuple(
            replace(h, observation_confidence=confidence) for h in grouped[i]
        )
        initial[i] = next(
            h for h in result[i] if h.candidate_index == selected[i].candidate_index
        )
    return result, initial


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
    proposed_scale: ScaleState
    if config.selection_algorithm == "direct_joint_gn_v1":
        assert isinstance(current_scale, float)
        proposed_scale, proposed_poses = joint_proposal(
            tuple(selected[i] for i in frame_indices),
            current_scale,
            current_poses,
            config,
        )
    else:
        proposed_scale, proposed_poses = _alternating_proposal(
            selected, frame_indices, current_scale, current_poses, config
        )
    return _line_search(
        selected,
        frame_indices,
        current_scale,
        current_poses,
        proposed_scale,
        proposed_poses,
        config,
        trace_details,
    )


def _alternating_proposal(
    selected: dict[int, HypothesisData],
    frame_indices: tuple[int, ...],
    current_scale: ScaleState,
    current_poses: tuple[PoseState, ...],
    config: GroundingConfig,
) -> tuple[ScaleState, tuple[PoseState, ...]]:
    fixed = config.selection_algorithm == "direct_rms_scale_v1"
    raw_poses = (
        current_poses
        if fixed
        else _refine_poses(selected, current_scale, config, frame_indices, smooth=False)
    )
    proposed_scale: ScaleState
    if fixed:
        proposed_scale = current_scale
    elif isinstance(current_scale, np.ndarray):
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
    return proposed_scale, proposed_poses


def _line_search(
    selected: dict[int, HypothesisData],
    frame_indices: tuple[int, ...],
    current_scale: ScaleState,
    current_poses: tuple[PoseState, ...],
    proposed_scale: ScaleState,
    proposed_poses: tuple[PoseState, ...],
    config: GroundingConfig,
    trace_details: dict[str, object] | None,
) -> tuple[ScaleState, tuple[PoseState, ...]]:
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
        if (
            config.selection_algorithm == "direct_current_state_argmin_v2"
            and len(frame_indices) > 1
        ):
            # The centroid uses the IRLS weights, but the loss denominator is
            # the original match mass. Retain the robust attenuation across
            # observations. For a single frame this factor cancels exactly.
            alpha *= total / (float(np.sum(hypothesis.weights)) + _EPSILON)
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
                "observation_confidence": selected[index].observation_confidence,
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


def _correct_weak_axis(
    result: TrackGroundingSolution,
    hypotheses: tuple[HypothesisData, ...],
    center: NDArray[np.float64],
    config: GroundingConfig,
    trace: list[dict[str, object]] | None,
    camera_origins: Mapping[str, NDArray[np.float64]] | None,
) -> TrackGroundingSolution:
    """Anchor translation when rotation about the longest axis is ambiguous.

    For scatter eigenvalues a <= b <= c the weakest angular constraint is a+b.
    A track-wide fraction avoids switching between centers at each occlusion.
    Keep the sparse rotation, scale, selection and optimization history.
    """
    lookup = {h.hypothesis_sha256: h for h in hypotheses}
    first: dict[int, HypothesisData] = {}
    for h in hypotheses:
        if h.frame_index not in first or (
            h.candidate_index < first[h.frame_index].candidate_index
        ):
            first[h.frame_index] = h
    ratios = []
    for obs in result.observations:
        h = lookup[obs.hypothesis_sha256]
        weights = h.weights / h.weights.max()
        weights /= weights.sum()
        points = h.canonical_points - weights @ h.canonical_points
        values = np.linalg.eigvalsh(points.T @ (points * weights[:, None]))
        total = float(values.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Invalid selected correspondence spread")
        ratios.append(max(0.0, float(values[0] + values[1])) / total)
    ratio = float(np.median(ratios))
    fraction = max(0.0, 1.0 - 10.0 * ratio)
    if trace is not None:
        trace.append(
            {
                "event": "weak_axis_translation",
                "median_ratio": ratio,
                "render_fraction": fraction,
            }
        )
    if fraction == 0.0:
        return result
    updated = []
    for obs in result.observations:
        request = first[obs.frame_index].render_request
        assert request is not None  # reference_scale validated every candidate.
        seed = request.render_initialization
        anchor = np.asarray(seed.rotation) @ center * seed.scale + seed.translation
        target = anchor - obs.pose.rotation @ center * result.shared_scale
        translation = target * fraction + obs.pose.translation * (1.0 - fraction)
        if camera_origins is not None:
            # A mask can constrain the image-plane offset even when depth
            # is unreliable. Preserve the fitted component along the ray.
            position = obs.pose.translation
            ray = (
                position
                + obs.pose.rotation @ center * result.shared_scale
                - camera_origins[obs.frame_id]
            )
            length = float(np.linalg.norm(ray))
            if length <= _EPSILON or not np.isfinite(length):
                updated.append(obs)
                continue
            ray /= length
            delta = translation - position
            translation = position + (delta - (delta @ ray) * ray)
        updated.append(
            _observation_solution(
                lookup[obs.hypothesis_sha256],
                result.shared_scale,
                PoseState(obs.pose.rotation, translation),
                config,
            )
        )
    return replace(result, observations=tuple(updated))


def _dense_update(
    result: TrackGroundingSolution,
    hypotheses: tuple[HypothesisData, ...],
    config: GroundingConfig,
    prior: float,
    support: DenseSupport,
    trace: list[dict[str, object]] | None,
) -> TrackGroundingSolution:
    poses = {o.frame_index: o.pose for o in result.observations}
    if len(poses) < 4:
        return result
    surface, frames = support(tuple(poses), prior)
    fit = refine_mixed_track(
        surface,
        dict.fromkeys(poses, result.shared_scale),
        poses,
        frames,
        reference_scale=prior,
        neighbor_refit=(
            config.selection_algorithm == "direct_completion_neighbor_v1"
            or config.uses_neighbor_centroid
            or config.refines_canonical_axes
        ),
    )
    accepted = (
        fit is not None and config.scale_min <= fit.shared_scale <= config.scale_max
    )
    if trace is not None:
        trace.append(
            {
                "event": "dense_refinement",
                "accepted": accepted,
                "fitted": [] if fit is None else list(fit.fitted),
                "sparse_scale": result.shared_scale,
                "proposed_scale": None if fit is None else fit.shared_scale,
            }
        )
    if fit is None or not accepted:
        return result
    if (
        config.selection_algorithm == "direct_completion_centroid_v1"
        or config.uses_neighbor_centroid
    ):
        times = {o.frame_index: o.timestamp_seconds for o in result.observations}
        fit, iterations = refine_centroids(surface, fit, times)
        if trace is not None:
            trace[-1]["centroid_iterations"] = iterations
            trace[-1]["centroid_accepted"] = iterations > 0
    selected = {h.hypothesis_sha256: h for h in hypotheses}
    observations = tuple(
        _observation_solution(
            selected[o.hypothesis_sha256],
            fit.shared_scale,
            fit.poses[o.frame_index],
            config,
        )
        for o in result.observations
    )
    return replace(result, shared_scale=fit.shared_scale, observations=observations)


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
