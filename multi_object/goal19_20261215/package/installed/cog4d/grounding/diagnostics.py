"""Trajectory diagnostics shared by replay tools and regression tests."""

from __future__ import annotations

import numpy as np

from cog4d.contracts import GroundedTrack
from cog4d.grounding.geometry import rotation_distance, rotation_log


def track_diagnostics(tracks: tuple[GroundedTrack, ...]) -> dict[str, object]:
    """Summarize pose jitter without using any ground-truth trajectory."""

    return {track.track_uid: _one_track_diagnostics(track) for track in tracks}


def _one_track_diagnostics(track: GroundedTrack) -> dict[str, object]:
    observations = track.trajectory.observations
    rotations = [
        np.asarray(item.pose.rotation, dtype=np.float64) for item in observations
    ]
    translations = [
        np.asarray(item.pose.translation, dtype=np.float64) for item in observations
    ]
    timestamps = np.asarray(
        [item.timestamp_seconds for item in observations], dtype=np.float64
    )
    translation_steps = np.asarray(
        [
            np.linalg.norm(second - first)
            for first, second in zip(translations, translations[1:], strict=False)
        ],
        dtype=np.float64,
    )
    rotation_steps = np.asarray(
        [
            np.degrees(rotation_distance(first, second))
            for first, second in zip(rotations, rotations[1:], strict=False)
        ],
        dtype=np.float64,
    )
    angular_velocity = np.asarray(
        [
            rotation_log(second @ first.T) / delta
            for first, second, delta in zip(
                rotations,
                rotations[1:],
                np.diff(timestamps),
                strict=False,
            )
        ]
    )
    angular_acceleration = np.asarray(
        [
            np.linalg.norm(second - first)
            for first, second in zip(
                angular_velocity,
                angular_velocity[1:],
                strict=False,
            )
        ],
        dtype=np.float64,
    )
    candidate_indices = [item.selected_candidate_index for item in observations]
    return {
        "observation_count": len(observations),
        "shared_scale": track.shared_scale,
        "candidate_switches": sum(
            first != second
            for first, second in zip(
                candidate_indices,
                candidate_indices[1:],
                strict=False,
            )
        ),
        "mean_geometric_residual": float(
            np.mean([item.residual for item in observations])
        ),
        "translation_step": _distribution(translation_steps),
        "rotation_step_degrees": _distribution(rotation_steps),
        "angular_velocity_change": _distribution(angular_acceleration),
    }


def _distribution(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"median": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95.0)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }
