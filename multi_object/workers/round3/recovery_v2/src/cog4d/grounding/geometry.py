"""Numerical primitives for robust Sim(3), SE(3), and trajectory fitting."""

from __future__ import annotations

import sys

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState

_EPSILON = 1e-12
_ROBUST_SMOOTHING_ITERATIONS = 6
# Relative to the strongest direction: planar support is valid, a line is not.
_MIN_REGISTRATION_RANK_RATIO = 1e-12
_NEAR_PI_ANGLE = 1e-4


def rotate_points(
    points: NDArray[np.float64], rotation: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply one rotation to row vectors, including strided point arrays."""
    if sys.platform == "darwin":
        # Avoid intermittent Accelerate dgemm crashes for (N, 3) @ (3, 3).T.
        # optimize=False keeps this contraction out of BLAS.
        return np.asarray(
            np.einsum("...j,ij->...i", points, rotation, optimize=False),
            dtype=np.float64,
        )
    return points @ rotation.T


def transform_points(
    points: NDArray[np.float64],
    scale: float,
    pose: PoseState,
) -> NDArray[np.float64]:
    return scale * rotate_points(points, pose.rotation) + pose.translation


def residuals(
    canonical: NDArray[np.float64],
    scene: NDArray[np.float64],
    scale: float,
    pose: PoseState,
) -> NDArray[np.float64]:
    return np.linalg.norm(transform_points(canonical, scale, pose) - scene, axis=1)


def huber_weights(values: NDArray[np.float64], delta: float) -> NDArray[np.float64]:
    result = np.ones_like(values, dtype=np.float64)
    large = values > delta
    result[large] = delta / np.maximum(values[large], _EPSILON)
    return result


def huber_cost(values: NDArray[np.float64], delta: float) -> NDArray[np.float64]:
    absolute = np.abs(values)
    return np.where(
        absolute <= delta,
        0.5 * absolute * absolute,
        delta * (absolute - 0.5 * delta),
    )


def _require_rank_two(spectrum: NDArray[np.float64], name: str) -> None:
    """Reject rank-zero/one support using a descending, unit-relative spectrum."""

    if spectrum[0] <= 0.0 or spectrum[1] <= _MIN_REGISTRATION_RANK_RATIO * spectrum[0]:
        raise ValueError(f"{name} is geometrically degenerate: rank below two")


def _validate_registration_support(
    centered_canonical: NDArray[np.float64],
    centered_scene: NDArray[np.float64],
    normalized_weights: NDArray[np.float64],
) -> None:
    """Require non-collinear effective support on both sides of registration."""

    for name, points in (
        ("canonical support", centered_canonical),
        ("scene support", centered_scene),
    ):
        scatter = (normalized_weights[:, None] * points).T @ points
        _require_rank_two(np.linalg.eigvalsh(scatter)[::-1], name)


def weighted_rigid_fit(
    canonical: NDArray[np.float64],
    scene: NDArray[np.float64],
    weights: NDArray[np.float64],
    scale: float,
) -> PoseState:
    """Solve rotation and translation for a fixed positive scale."""

    if scale <= 0.0:
        raise ValueError("fixed scale must be positive")
    normalized = weights / max(float(np.sum(weights)), _EPSILON)
    canonical_center = np.sum(canonical * normalized[:, None], axis=0)
    scene_center = np.sum(scene * normalized[:, None], axis=0)
    centered_canonical = canonical - canonical_center
    centered_scene = scene - scene_center
    _validate_registration_support(centered_canonical, centered_scene, normalized)
    covariance = (normalized[:, None] * centered_canonical).T @ centered_scene
    left, singular, right_transpose = np.linalg.svd(covariance, full_matrices=False)
    _require_rank_two(singular, "correspondence covariance")
    correction = np.eye(3, dtype=np.float64)
    if np.linalg.det(right_transpose.T @ left.T) < 0.0:
        correction[-1, -1] = -1.0
    rotation = right_transpose.T @ correction @ left.T
    translation = scene_center - scale * (rotation @ canonical_center)
    return PoseState(rotation=rotation, translation=translation)


def weighted_similarity_fit(
    canonical: NDArray[np.float64],
    scene: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[float, PoseState]:
    """Solve a proper weighted Sim(3) mapping canonical into scene space."""

    normalized = weights / max(float(np.sum(weights)), _EPSILON)
    canonical_center = np.sum(canonical * normalized[:, None], axis=0)
    scene_center = np.sum(scene * normalized[:, None], axis=0)
    centered_canonical = canonical - canonical_center
    centered_scene = scene - scene_center
    _validate_registration_support(centered_canonical, centered_scene, normalized)
    covariance = (normalized[:, None] * centered_canonical).T @ centered_scene
    left, singular, right_transpose = np.linalg.svd(covariance, full_matrices=False)
    _require_rank_two(singular, "correspondence covariance")
    signs = np.ones(3, dtype=np.float64)
    if np.linalg.det(right_transpose.T @ left.T) < 0.0:
        signs[-1] = -1.0
    rotation = right_transpose.T @ np.diag(signs) @ left.T
    variance = float(
        np.sum(normalized * np.sum(centered_canonical * centered_canonical, axis=1))
    )
    if variance <= 0.0:
        raise ValueError("canonical correspondences are geometrically degenerate")
    scale = float(np.sum(singular * signs) / variance)
    if not np.isfinite(scale) or scale <= _EPSILON:
        raise ValueError("similarity fit produced a non-positive scale")
    translation = scene_center - scale * (rotation @ canonical_center)
    return scale, PoseState(rotation=rotation, translation=translation)


def robust_rigid_fit(
    canonical: NDArray[np.float64],
    scene: NDArray[np.float64],
    base_weights: NDArray[np.float64],
    scale: float,
    delta: float,
    iterations: int = 6,
) -> PoseState:
    weights = np.asarray(base_weights, dtype=np.float64).copy()
    pose = weighted_rigid_fit(canonical, scene, weights, scale)
    for _ in range(iterations):
        robust = huber_weights(residuals(canonical, scene, scale, pose), delta)
        updated = base_weights * robust
        if float(np.sum(updated)) <= _EPSILON:
            break
        pose = weighted_rigid_fit(canonical, scene, updated, scale)
        weights = updated
    return pose


def robust_similarity_fit(
    canonical: NDArray[np.float64],
    scene: NDArray[np.float64],
    base_weights: NDArray[np.float64],
    delta: float,
    iterations: int = 6,
) -> tuple[float, PoseState]:
    weights = np.asarray(base_weights, dtype=np.float64).copy()
    scale, pose = weighted_similarity_fit(canonical, scene, weights)
    for _ in range(iterations):
        robust = huber_weights(residuals(canonical, scene, scale, pose), delta)
        updated = base_weights * robust
        if float(np.sum(updated)) <= _EPSILON:
            break
        scale, pose = weighted_similarity_fit(canonical, scene, updated)
        weights = updated
    return scale, pose


def rotation_exp(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    angle = float(np.linalg.norm(vector))
    if angle <= 1e-10:
        skew = _skew(vector)
        return np.eye(3) + skew + 0.5 * (skew @ skew)
    axis = vector / angle
    skew = _skew(axis)
    return np.asarray(
        np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew),
        dtype=np.float64,
    )


def rotation_log(rotation: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the principal SO(3) logarithm, including rotations near pi."""

    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    sine_axis = 0.5 * np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=np.float64,
    )
    sine = float(np.linalg.norm(sine_axis))
    # Unlike arccos(trace), atan2 retains the distance to pi when the trace
    # rounds to -1. The skew part supplies the sine without dividing by it.
    angle = float(np.arctan2(sine, cosine))
    if angle <= 1e-10:
        return sine_axis
    if np.pi - angle <= _NEAR_PI_ANGLE:
        # The symmetric part has the rotation axis as its leading eigenvector.
        # Use the skew part only to choose its sign on either side of pi.
        _, vectors = np.linalg.eigh(0.5 * (rotation + rotation.T))
        axis = vectors[:, -1]
        if float(np.dot(axis, sine_axis)) < 0.0:
            axis = -axis
        return angle * axis
    return (angle / sine) * sine_axis


def rotation_distance(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(rotation_log(first.T @ second)))


def smooth_pose_sequence(
    raw_poses: tuple[PoseState, ...],
    timestamps: NDArray[np.float64],
    data_weights: NDArray[np.float64],
    translation_weight: float,
    rotation_weight: float,
    translation_delta: float,
    rotation_delta: float,
) -> tuple[PoseState, ...]:
    """Robustly regularize consecutive physical velocities on real timestamps."""

    count = len(raw_poses)
    time_values = _validated_timestamps(timestamps, count)
    if count < 3 or (translation_weight <= 0.0 and rotation_weight <= 0.0):
        return raw_poses
    regularizer = _velocity_difference_matrix(time_values)
    data = np.diag(np.maximum(data_weights, 1e-6))
    translations = np.stack([pose.translation for pose in raw_poses], axis=0)
    smoothed_t = _smooth_vectors(
        translations,
        data,
        regularizer,
        translation_weight,
        translation_delta,
    )

    smoothed_rotations = _smooth_rotations(
        tuple(pose.rotation for pose in raw_poses),
        time_values,
        data,
        regularizer,
        rotation_weight,
        rotation_delta,
    )
    return tuple(
        PoseState(rotation=smoothed_rotations[index], translation=smoothed_t[index])
        for index in range(count)
    )


def trajectory_cost(
    poses: tuple[PoseState, ...],
    timestamps: NDArray[np.float64],
    translation_weight: float,
    rotation_weight: float,
    translation_delta: float,
    rotation_delta: float,
) -> float:
    """Evaluate the paper's robust consecutive-velocity temporal prior."""

    time_values = _validated_timestamps(timestamps, len(poses))
    if len(poses) < 3:
        return 0.0
    translation_changes: list[float] = []
    rotation_changes: list[float] = []
    for index in range(1, len(poses) - 1):
        delta_ab = float(time_values[index] - time_values[index - 1])
        delta_bc = float(time_values[index + 1] - time_values[index])
        velocity_ab = (
            poses[index].translation - poses[index - 1].translation
        ) / delta_ab
        velocity_bc = (
            poses[index + 1].translation - poses[index].translation
        ) / delta_bc
        angular_ab = (
            rotation_log(poses[index].rotation @ poses[index - 1].rotation.T) / delta_ab
        )
        angular_bc = (
            rotation_log(poses[index + 1].rotation @ poses[index].rotation.T) / delta_bc
        )
        translation_changes.append(float(np.linalg.norm(velocity_bc - velocity_ab)))
        rotation_changes.append(float(np.linalg.norm(angular_bc - angular_ab)))
    translation_term = float(
        np.sum(huber_cost(np.asarray(translation_changes), translation_delta))
    )
    rotation_term = float(
        np.sum(huber_cost(np.asarray(rotation_changes), rotation_delta))
    )
    return translation_weight * translation_term + rotation_weight * rotation_term


def _smooth_vectors(
    values: NDArray[np.float64],
    data: NDArray[np.float64],
    regularizer: NDArray[np.float64],
    weight: float,
    delta: float,
) -> NDArray[np.float64]:
    if weight <= 0.0:
        return values.copy()
    result = values.copy()
    for _ in range(_ROBUST_SMOOTHING_ITERATIONS):
        changes = regularizer @ result
        robust = huber_weights(np.linalg.norm(changes, axis=1), delta)
        weighted_regularizer = robust[:, None] * regularizer
        system = data + weight * (regularizer.T @ weighted_regularizer)
        updated = np.linalg.solve(system, data @ values)
        if np.allclose(updated, result, atol=1e-9, rtol=0.0):
            return updated
        result = updated
    return result


def _smooth_rotations(
    raw: tuple[NDArray[np.float64], ...],
    timestamps: NDArray[np.float64],
    data: NDArray[np.float64],
    regularizer: NDArray[np.float64],
    weight: float,
    delta: float,
) -> tuple[NDArray[np.float64], ...]:
    """Apply local world-frame corrections anchored to every measured rotation.

    The velocity matrix is a local Jacobian approximation, not a global
    Euclidean rotation path. Accept corrections only against the actual SO(3)
    velocity prior with the configured Huber delta.
    """

    if weight <= 0.0:
        return raw

    def terms(
        rotations: tuple[NDArray[np.float64], ...],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        offsets = np.stack(
            [
                rotation_log(value @ anchor.T)
                for value, anchor in zip(rotations, raw, strict=True)
            ]
        )
        velocities = np.stack(
            [
                rotation_log(second @ first.T) / dt
                for first, second, dt in zip(
                    rotations[:-1], rotations[1:], np.diff(timestamps), strict=True
                )
            ]
        )
        changes = np.diff(velocities, axis=0)
        cost = 0.5 * float(np.sum(offsets * (data @ offsets)))
        cost += weight * float(
            np.sum(huber_cost(np.linalg.norm(changes, axis=1), delta))
        )
        return offsets, changes, cost

    result = raw
    for _ in range(_ROBUST_SMOOTHING_ITERATIONS):
        offsets, changes, cost = terms(result)
        robust = huber_weights(np.linalg.norm(changes, axis=1), delta)
        system = data + weight * (regularizer.T @ (robust[:, None] * regularizer))
        gradient = data @ offsets + weight * (
            regularizer.T @ (robust[:, None] * changes)
        )
        correction = np.linalg.solve(system, -gradient)
        accepted = False
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
            proposed = tuple(
                rotation_exp(step * vector) @ rotation
                for vector, rotation in zip(correction, result, strict=True)
            )
            if terms(proposed)[2] < cost:
                result = proposed
                accepted = True
                break
        if not accepted or np.max(np.linalg.norm(step * correction, axis=1)) < 1e-9:
            break
    return result


def _velocity_difference_matrix(
    timestamps: NDArray[np.float64],
) -> NDArray[np.float64]:
    result = np.zeros((len(timestamps) - 2, len(timestamps)), dtype=np.float64)
    for index in range(len(timestamps) - 2):
        delta_ab = float(timestamps[index + 1] - timestamps[index])
        delta_bc = float(timestamps[index + 2] - timestamps[index + 1])
        result[index, index : index + 3] = (
            1.0 / delta_ab,
            -(1.0 / delta_ab + 1.0 / delta_bc),
            1.0 / delta_bc,
        )
    return result


def _validated_timestamps(
    timestamps: NDArray[np.float64], count: int
) -> NDArray[np.float64]:
    result = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ValueError("timestamps must contain one finite value per pose")
    if count > 1 and np.any(np.diff(result) <= 0.0):
        raise ValueError("timestamps must be strictly increasing")
    return result


def _skew(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    x_value, y_value, z_value = vector
    return np.array(
        [
            [0.0, -z_value, y_value],
            [z_value, 0.0, -x_value],
            [-y_value, x_value, 0.0],
        ],
        dtype=np.float64,
    )
