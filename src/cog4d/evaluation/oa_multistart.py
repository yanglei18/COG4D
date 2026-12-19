"""Opt-in OA registration diagnostic. The default evaluator remains unchanged."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import AlignmentEstimate, EvaluationProtocol, SimilarityTransform
from cog4d.evaluation import geometry as geo

_Points = NDArray[np.float64]
_Matches = tuple[_Points, NDArray[np.int64]]
_Query = Callable[[SimilarityTransform], _Matches]


def _full_starts(source: _Points, target: _Points) -> Iterator[SimilarityTransform]:
    x, y = source.mean(0), target.mean(0)
    scale = np.linalg.norm(target - y) / np.linalg.norm(source - x)
    left, right = geo._pca_bases(target), geo._pca_bases(source)

    def centered(rotation: _Points) -> SimilarityTransform:
        return SimilarityTransform(
            scale=float(scale),
            rotation=geo._matrix3(rotation),
            translation=geo._vector3(y - scale * (rotation @ x)),
        )

    yield centered(np.eye(3))
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            rotation = left @ (np.eye(3)[:, order] * signs) @ right.T
            if np.linalg.det(rotation) > 0:
                yield centered(rotation)


def _refine(
    source: _Points,
    target: _Points,
    protocol: EvaluationProtocol,
    matches: _Matches,
    query: _Query,
    count: int,
) -> tuple[AlignmentEstimate, _Points]:
    distances, indices = matches
    previous = float(distances.mean())
    for _step in range(1, protocol.alignment_max_iterations + 1):
        keep = np.argsort(distances, kind="stable")[:count]
        transform = geo._umeyama(source[keep], target[indices[keep]])
        distances, indices = query(transform)
        score = float(distances.mean())
        converged = abs(score - previous) <= protocol.alignment_tolerance * max(
            1.0, previous
        )
        if converged:
            break
        previous = score
    return AlignmentEstimate(transform, _step, converged, score), distances


def estimate_oa_multistart(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
    protocol: EvaluationProtocol,
    seed: int,
) -> AlignmentEstimate:
    """Minimize one-way trimmed MSE across the default and two full-PCA starts.

    Preserve the baseline on ties or invalid extra starts. Baseline failures
    propagate. Each start has its own iteration budget. As in geometry, the
    returned mean_distance is untrimmed. No thresholded metric is consulted.
    """
    best = geo.estimate_proper_similarity(source, target, protocol, seed)
    a = geo.deterministic_point_sample(source, protocol.alignment_sample_count, seed)
    b = geo.deterministic_point_sample(target, protocol.alignment_sample_count, seed)
    count = max(3, int(np.ceil(len(a) * protocol.alignment_trim_fraction)))
    tree = geo._CKDTree(b) if geo._CKDTree is not None else None  # type: ignore[attr-defined]

    def query(transform: SimilarityTransform) -> _Matches:
        moved = geo.apply_similarity(a, transform)
        if tree is None:
            return geo.nearest_neighbor(moved, b, protocol.nn_chunk_size)
        distances, indices = tree.query(moved)
        return distances, indices

    def risk(distances: _Points) -> float:
        keep = np.argsort(distances, kind="stable")[:count]
        return float(np.mean(distances[keep] ** 2))

    best_loss = risk(query(best.transform)[0])
    try:
        starts = [
            query(t)
            for t in _full_starts(
                geo._points(source, "source"), geo._points(target, "target")
            )
        ]
    except (ValueError, np.linalg.LinAlgError):
        return best
    first = min(starts, key=lambda item: item[0].mean())
    second = min(starts, key=lambda item: risk(item[0]))
    for matches in [first] if first is second else [first, second]:
        try:
            fit, distances = _refine(a, b, protocol, matches, query, count)
        except (ValueError, np.linalg.LinAlgError):
            continue
        loss = risk(distances)
        if loss < best_loss:
            best, best_loss = fit, loss
    return best
