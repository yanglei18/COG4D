"""Register two complete shape predictions before assessing visible support."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from cog4d.completion.consensus import Points, _points
from cog4d.grounding.geometry import transform_points, weighted_similarity_fit
from cog4d.grounding.models import PoseState


@dataclass(frozen=True)
class CompletionAlignment:
    scale: float
    pose: PoseState
    error: float

    def apply(self, vertices: Points) -> Points:
        """Apply one proper similarity to all vertices, preserving mesh topology."""
        return transform_points(_points(vertices), self.scale, self.pose)


def _normalize(samples: Points) -> tuple[Points, Points, float, Points]:
    points = _points(samples)
    if len(points) < 64:
        raise ValueError("expected at least 64 area samples per completion")
    center = points.mean(axis=0)
    centered = points - center
    size = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    if not np.isfinite(size) or size <= 0:
        raise ValueError("zero or invalid extent")
    x = centered / size
    values, axes = np.linalg.eigh(x.T @ x)
    if values[1] <= 1e-10 * values[2]:
        raise ValueError("completion samples are collinear")
    return x, center, size, axes


def align_completions(surface: Points, anchor: Points) -> CompletionAlignment:
    """Rebase a candidate onto a previously grounded canonical shape.

    Use shuffled area samples of two full meshes, never reference geometry.
    Compare proper principal-axis hypotheses with bidirectional distances.
    Iterations give equal mass to the two surfaces and retain the lowest
    symmetric loss. Symmetries can leave orientation ambiguous. Callers should
    compare projected contours on other input frames before replacing a mesh.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    x, a, sx, u = _normalize(surface)
    y, b, sy, v = _normalize(anchor)
    x, y = x[:8192], y[:8192]
    small_x, small_y = x[:1024], y[:1024]
    tx, ty = cKDTree(small_x), cKDTree(small_y)
    rotations = [np.eye(3)]
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            r = (v[:, order] * signs) @ u.T
            if np.linalg.det(r) > 0:
                rotations.append(r)

    def cost(r: Points) -> float:
        return float(
            ty.query(small_x @ r.T)[0].mean() + tx.query(small_y @ r)[0].mean()
        )

    tx_full, ty_full = cKDTree(x), cKDTree(y)
    best: CompletionAlignment | None = None
    for initial in sorted(rotations, key=cost)[:2]:
        scale = 1.0
        pose = PoseState(initial, np.zeros(3))
        for _ in range(14):
            forward, j = ty_full.query(transform_points(x, scale, pose))
            inverse = (y - pose.translation) @ pose.rotation / scale
            backward, i = tx_full.query(inverse)
            backward *= scale
            error = float((forward.mean() + backward.mean()) / 2)
            if best is None or error < best.error:
                ratio = scale * sy / sx
                offset = b + sy * pose.translation - ratio * (pose.rotation @ a)
                best = CompletionAlignment(
                    ratio, PoseState(pose.rotation, offset), error
                )
            if error < 1e-10:
                return best

            def weights(d: Points) -> Points:
                w = 1 / np.maximum(0.04, d)
                return np.asarray(w / w.sum())

            new_scale, new_pose = weighted_similarity_fit(
                np.vstack((x, x[i])),
                np.vstack((y[j], y)),
                np.r_[weights(forward), weights(backward)],
            )
            if not 0.80 <= new_scale <= 1.25:
                break
            scale, pose = new_scale, new_pose
    assert best is not None
    return best
