"""Independent bidirectional ICP cross-check. Never used by the scoring pipeline."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import EvaluationProtocol, SimilarityTransform
from cog4d.evaluation.geometry import (
    _initial_similarity_candidates,
    _umeyama,
    apply_similarity,
    deterministic_point_sample,
    nearest_neighbor,
)

Points = NDArray[np.float64]


def check_registration(
    prediction: Points, reference: Points, protocol: EvaluationProtocol, seed: int
) -> tuple[SimilarityTransform, dict[str, float]]:
    """Compare directional drift against a balanced fit on identical samples.

    Keep the same initialization, association budget and proper Sim(3) update.
    Trim each direction separately, using equal numbers of pairs. The best
    accepted step minimizes a trimmed two-way distance, never a surface score.
    """
    n = protocol.alignment_sample_count
    x = deterministic_point_sample(prediction, n, seed)
    y = deterministic_point_sample(reference, n, seed)
    k = min(len(x), len(y))
    if k < 3:
        raise ValueError("At least three points per cloud are required")
    for cloud in (x, y):
        if np.linalg.matrix_rank(cloud - cloud.mean(0)) < 2:
            raise ValueError("Degenerate registration input")
    k = max(3, int(np.ceil(k * protocol.alignment_trim_fraction)))
    chunk = protocol.nn_chunk_size
    fit = min(
        _initial_similarity_candidates(x, y, chunk),
        key=lambda c: c.mean_distance,
    ).transform
    best = fit
    best_error = float("inf")
    best_step = 0
    for step in range(protocol.alignment_max_iterations + 1):
        z = apply_similarity(x, fit)
        forward, j = nearest_neighbor(z, y, chunk)
        backward, i = nearest_neighbor(y, z, chunk)
        a = np.argsort(forward, kind="stable")[:k]
        b = np.argsort(backward, kind="stable")[:k]
        error = float(
            np.sqrt((forward[a] @ forward[a] + backward[b] @ backward[b]) / (2 * k))
        )
        if error >= best_error:
            break
        improvement = best_error - error
        best, best_error, best_step = fit, error, step
        if improvement <= protocol.alignment_tolerance or (
            step == protocol.alignment_max_iterations
        ):
            break
        src = np.concatenate((x[a], x[i[b]]))
        dst = np.concatenate((y[j[a]], y[b]))
        cov = (dst - dst.mean(0)).T @ (src - src.mean(0))
        if np.linalg.matrix_rank(cov) < 2:
            raise ValueError("Degenerate registration pairs")
        fit = _umeyama(src, dst)
    return best, {
        "best_step": best_step,
        "trimmed_rms_m": best_error,
        "scale": best.scale,
    }


def reference_spread(points: Points) -> dict[str, float]:
    """Report sampling redundancy and directionality without relabeling points."""
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite [N, 3] reference points")
    if len(points) < 3:
        raise ValueError("At least three reference points are required")
    sigmas = np.linalg.svd(points - points.mean(0), compute_uv=False)
    if sigmas[0] == 0:
        raise ValueError("No reference extent")
    return {
        "unique_fraction": len(np.unique(points, axis=0)) / len(points),
        "minor_major_ratio": float(sigmas[-1] / sigmas[0]),
        "rms_radius_m": float(np.linalg.norm(sigmas) / np.sqrt(len(points))),
    }
