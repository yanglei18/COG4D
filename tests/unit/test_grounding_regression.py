"""Exercise the numeric contracts of the released CPU grounding solver."""

import numpy as np
import pytest

from cog4d.full_config import GroundingConfig
from cog4d.grounding import HypothesisData, solve_track_grounding
from cog4d.grounding.geometry import (
    rotation_exp,
    rotation_log,
    weighted_rigid_fit,
    weighted_similarity_fit,
)


@pytest.mark.parametrize("offset", [-1e-7, 0, 1e-7])
def test_half_turn_preserves_rotation(offset: float) -> None:
    axis = np.array([1.0, -2.0, 3.0]) / np.sqrt(14)
    rotation = rotation_exp(axis * (np.pi + offset))
    np.testing.assert_allclose(
        rotation_exp(rotation_log(rotation)), rotation, atol=1e-10
    )


@pytest.mark.parametrize("side", ["canonical", "scene"])
def test_collinear_pairs_fail_on_either_side(side: str) -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    line = np.arange(4)[:, None] * np.array([[1.0, -2.0, 3.0]])
    a, b = (line, points) if side == "canonical" else (points, line)
    with pytest.raises(ValueError, match=f"{side} support.*degenerate"):
        weighted_similarity_fit(a, b, np.ones(4))
    with pytest.raises(ValueError, match=f"{side} support.*degenerate"):
        weighted_rigid_fit(a, b, np.ones(4), scale=1.0)


def test_partial_planar_views_keep_one_scale_across_a_gap() -> None:
    xy = np.indices((5, 5)).reshape(2, -1).T / 10.0
    points = np.column_stack((xy, np.zeros(len(xy))))
    rotation = rotation_exp(np.array([0.1, 0.3, -0.2]))
    views = []
    for frame, count in [(0, 25), (2, 15), (3, 20)]:
        canonical = points[:count]
        translation = np.array([0.02 * frame, 0.1, 1.25])
        views.append(
            HypothesisData(
                sequence_id="synthetic",
                track_uid="plate",
                frame_id=str(frame),
                frame_index=frame,
                timestamp_seconds=float(frame),
                candidate_index=0,
                canonical_points=canonical,
                scene_points=1.5 * canonical @ rotation.T + translation,
                weights=np.ones(count),
                hypothesis_sha256=f"{frame:064x}",
            )
        )
    result = solve_track_grounding(tuple(views), GroundingConfig())
    assert result.scale_mode == "shared"
    assert result.shared_scale == pytest.approx(1.5, abs=1e-8)
    assert [item.frame_index for item in result.observations] == [0, 2, 3]
    for item in result.observations:
        np.testing.assert_allclose(item.pose.rotation, rotation, atol=1e-8)
        np.testing.assert_allclose(
            item.pose.translation,
            [0.02 * item.frame_index, 0.1, 1.25],
            atol=1e-8,
        )
