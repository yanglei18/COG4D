"""Trajectory-conditioned decoding of correspondence hypotheses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.full_config import GroundingConfig
from cog4d.grounding.geometry import (
    huber_cost,
    residuals,
    robust_rigid_fit,
    rotation_distance,
)
from cog4d.grounding.models import HypothesisData, PoseState

_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class _CandidateEvaluation:
    hypothesis: HypothesisData
    fitted_pose: PoseState
    unary_cost: float


def select_trajectory_conditioned(
    *,
    grouped: dict[int, tuple[HypothesisData, ...]],
    frame_indices: tuple[int, ...],
    scale: float | NDArray[np.float64],
    poses: tuple[PoseState, ...],
    config: GroundingConfig,
) -> dict[int, HypothesisData]:
    """Decode one hypothesis path using data and pose-transition consistency."""

    if len(frame_indices) != len(poses):
        raise ValueError("frame_indices and poses must have equal length")
    if not frame_indices:
        raise ValueError("trajectory selection requires observations")
    evaluated = tuple(
        _evaluate_frame_candidates(
            grouped[frame_index],
            scale=float(scale[position]) if isinstance(scale, np.ndarray) else scale,
            state_pose=poses[position],
            config=config,
        )
        for position, frame_index in enumerate(frame_indices)
    )

    costs = [item.unary_cost for item in evaluated[0]]
    backpointers: list[tuple[int, ...]] = []
    for position in range(1, len(evaluated)):
        previous = evaluated[position - 1]
        current = evaluated[position]
        expected_previous = poses[position - 1]
        expected_current = poses[position]
        next_costs: list[float] = []
        frame_backpointers: list[int] = []
        for current_item in current:
            alternatives = tuple(
                (
                    costs[previous_position]
                    + _transition_cost(
                        previous_item.fitted_pose,
                        current_item.fitted_pose,
                        expected_previous,
                        expected_current,
                        config,
                    ),
                    previous_item.hypothesis.candidate_index,
                    previous_position,
                )
                for previous_position, previous_item in enumerate(previous)
            )
            best_cost, _, best_position = min(alternatives)
            next_costs.append(best_cost + current_item.unary_cost)
            frame_backpointers.append(best_position)
        costs = next_costs
        backpointers.append(tuple(frame_backpointers))

    last_position = min(
        range(len(evaluated[-1])),
        key=lambda position: (
            costs[position],
            evaluated[-1][position].hypothesis.candidate_index,
        ),
    )
    path = [last_position]
    for pointers in reversed(backpointers):
        path.append(pointers[path[-1]])
    path.reverse()
    return {
        frame_index: evaluated[position][path[position]].hypothesis
        for position, frame_index in enumerate(frame_indices)
    }


def _evaluate_frame_candidates(
    hypotheses: tuple[HypothesisData, ...],
    *,
    scale: float,
    state_pose: PoseState,
    config: GroundingConfig,
) -> tuple[_CandidateEvaluation, ...]:
    result: list[_CandidateEvaluation] = []
    for hypothesis in hypotheses:
        try:
            fitted_pose = robust_rigid_fit(
                hypothesis.canonical_points,
                hypothesis.scene_points,
                hypothesis.weights,
                scale,
                config.huber_delta,
            )
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            continue
        values = residuals(
            hypothesis.canonical_points,
            hypothesis.scene_points,
            scale,
            fitted_pose,
        )
        geometric = float(
            np.sum(hypothesis.weights * huber_cost(values, config.huber_delta))
            / (float(np.sum(hypothesis.weights)) + _EPSILON)
        ) / max(config.huber_delta * config.huber_delta, _EPSILON)
        state = _pose_disagreement(fitted_pose, state_pose, config)
        result.append(
            _CandidateEvaluation(
                hypothesis=hypothesis,
                fitted_pose=fitted_pose,
                unary_cost=(
                    hypothesis.observation_confidence * geometric
                    + config.hypothesis_state_weight * state
                ),
            )
        )
    if not result:
        raise ValueError("no candidate has a valid fixed-scale rigid fit")
    return tuple(sorted(result, key=lambda item: item.hypothesis.candidate_index))


def _transition_cost(
    previous: PoseState,
    current: PoseState,
    expected_previous: PoseState,
    expected_current: PoseState,
    config: GroundingConfig,
) -> float:
    candidate_translation = current.translation - previous.translation
    expected_translation = expected_current.translation - expected_previous.translation
    translation_error = (
        float(np.linalg.norm(candidate_translation - expected_translation))
        / config.hypothesis_translation_scale
    )

    candidate_rotation = current.rotation @ previous.rotation.T
    expected_rotation = expected_current.rotation @ expected_previous.rotation.T
    rotation_error = (
        rotation_distance(
            candidate_rotation,
            expected_rotation,
        )
        / config.hypothesis_rotation_scale
    )
    normalized = np.asarray([translation_error, rotation_error], dtype=np.float64)
    return config.hypothesis_transition_weight * float(
        np.sum(huber_cost(normalized, 1.0))
    )


def _pose_disagreement(
    candidate: PoseState,
    expected: PoseState,
    config: GroundingConfig,
) -> float:
    normalized = np.asarray(
        [
            float(np.linalg.norm(candidate.translation - expected.translation))
            / config.hypothesis_translation_scale,
            rotation_distance(candidate.rotation, expected.rotation)
            / config.hypothesis_rotation_scale,
        ],
        dtype=np.float64,
    )
    return float(np.sum(huber_cost(normalized, 1.0)))
