"""Deterministic sampling, proper Sim(3) alignment, and surface metrics."""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import (
    AlignmentEstimate,
    EvaluationProtocol,
    SimilarityTransform,
    SurfaceMetrics,
)
from cog4d.contracts.transforms import Matrix3

try:
    from scipy.spatial import cKDTree as _CKDTree  # type: ignore[import-untyped]
except ImportError:
    _CKDTree = None


@dataclass(frozen=True, slots=True)
class _SimilarityCandidate:
    transform: SimilarityTransform
    mean_distance: float


def _matrix3(value: NDArray[np.float64]) -> Matrix3:
    return (
        (float(value[0, 0]), float(value[0, 1]), float(value[0, 2])),
        (float(value[1, 0]), float(value[1, 1]), float(value[1, 2])),
        (float(value[2, 0]), float(value[2, 1]), float(value[2, 2])),
    )


def _vector3(value: NDArray[np.float64]) -> tuple[float, float, float]:
    return float(value[0]), float(value[1]), float(value[2])


def stable_seed(base_seed: int, identity: str) -> int:
    """Derive a process-independent NumPy seed from an artifact identity."""

    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:8], "big")) % (2**63 - 1)


def _points(value: NDArray[np.floating], name: str) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 1:
        raise ValueError(f"{name} must have shape [N, 3] with N >= 1")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


def deterministic_point_sample(
    points: NDArray[np.floating],
    count: int,
    seed: int,
) -> NDArray[np.float64]:
    """Sample a point set deterministically after canonical lexicographic sorting."""

    values = _points(points, "points")
    order = np.lexsort((values[:, 2], values[:, 1], values[:, 0]))
    canonical = values[order]
    if len(canonical) <= count:
        return canonical.copy()
    generator = np.random.default_rng(seed)
    selected = np.sort(generator.choice(len(canonical), size=count, replace=False))
    return canonical[selected]


def sample_mesh_surface(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    count: int,
    seed: int,
) -> NDArray[np.float64]:
    """Draw deterministic area-weighted samples from a triangular mesh."""

    vertex_array = _points(vertices, "mesh vertices")
    face_array = np.asarray(faces, dtype=np.int64)
    if face_array.ndim != 2 or face_array.shape[1] != 3 or len(face_array) < 1:
        raise ValueError("mesh faces must have shape [F, 3]")
    if np.any(face_array < 0) or np.any(face_array >= len(vertex_array)):
        raise ValueError("mesh face index is out of bounds")
    triangles = vertex_array[face_array]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = areas > np.finfo(np.float64).eps
    if not np.any(valid):
        raise ValueError("mesh contains no non-degenerate triangle")
    triangles = triangles[valid]
    probabilities = areas[valid] / float(np.sum(areas[valid]))
    generator = np.random.default_rng(seed)
    selected = generator.choice(len(triangles), size=count, p=probabilities)
    uv = generator.random((count, 2))
    root = np.sqrt(uv[:, :1])
    weights = np.concatenate(
        (1.0 - root, root * (1.0 - uv[:, 1:]), root * uv[:, 1:]), axis=1
    )
    return np.sum(triangles[selected] * weights[:, :, None], axis=1)


def apply_similarity(
    points: NDArray[np.floating],
    transform: SimilarityTransform,
) -> NDArray[np.float64]:
    values = _points(points, "points")
    rotation = np.asarray(transform.rotation, dtype=np.float64)
    translation = np.asarray(transform.translation, dtype=np.float64)
    return transform.scale * (values @ rotation.T) + translation


def nearest_neighbor(
    query: NDArray[np.floating],
    reference: NDArray[np.floating],
    chunk_size: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Exact NN with NumPy distance arithmetic and lowest-index tie breaking.

    SciPy is optional. Its tree only proposes neighbors; ambiguous distances are
    resolved using the same subtraction/einsum as the original NumPy backend.
    """

    if _CKDTree is None:
        return _nearest_neighbor_numpy(query, reference, chunk_size)
    queries = _points(query, "query")
    references = _points(reference, "reference")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    # Consecutive copies always tie with the first point in their run. Keep
    # runs in input order so sorted tree indices still break ties correctly.
    tree_points = references
    original_indices = None
    repeated = references[1:, 0] == references[:-1, 0]
    if repeated.any():
        repeated &= references[1:, 1] == references[:-1, 1]
        repeated &= references[1:, 2] == references[:-1, 2]
        if repeated.any():
            original_indices = np.flatnonzero(np.r_[True, ~repeated])
            tree_points = references[original_indices]
    tree = _CKDTree(tree_points)
    distances = np.empty(len(queries), dtype=np.float64)
    indices = np.empty(len(queries), dtype=np.int64)
    epsilon = np.finfo(np.float64).eps
    # Include squared distances rounded to zero by the legacy einsum arithmetic.
    underflow_radius = 8.0 * np.sqrt(np.nextafter(0.0, 1.0))
    for start in range(0, len(queries), chunk_size):
        batch = queries[start : start + chunk_size]
        candidate_distances, candidates = tree.query(batch, k=2, eps=0.0)
        nearest = np.asarray(candidates[:, 0], dtype=np.int64).copy()
        if np.any(nearest >= len(tree_points)):
            # Squared-distance overflow can make tree.query return its sentinel.
            (
                distances[start : start + len(batch)],
                indices[start : start + len(batch)],
            ) = _nearest_neighbor_numpy(batch, references, chunk_size)
            continue
        first = candidate_distances[:, 0]
        radius = np.nextafter(first + 64.0 * epsilon * first + underflow_radius, np.inf)
        ambiguous = np.flatnonzero(candidate_distances[:, 1] <= radius)
        for position in ambiguous:
            neighbors = np.asarray(
                sorted(
                    tree.query_ball_point(batch[position], radius[position], eps=0.0)
                ),
                dtype=np.int64,
            )
            delta = batch[position][None, None, :] - tree_points[neighbors][None, :, :]
            squared = np.einsum("ijk,ijk->ij", delta, delta)[0]
            nearest[position] = neighbors[int(np.argmin(squared))]
        if original_indices is not None:
            nearest = original_indices[nearest]
        delta = batch[:, None, :] - references[nearest][:, None, :]
        distances[start : start + len(batch)] = np.sqrt(
            np.einsum("ijk,ijk->ij", delta, delta)[:, 0]
        )
        indices[start : start + len(batch)] = nearest
    return distances, indices


def _nearest_neighbor_numpy(
    query: NDArray[np.floating],
    reference: NDArray[np.floating],
    chunk_size: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Original bounded NumPy backend, retained as fallback and reference."""

    queries = _points(query, "query")
    references = _points(reference, "reference")
    distances = np.empty(len(queries), dtype=np.float64)
    indices = np.empty(len(queries), dtype=np.int64)
    for query_start in range(0, len(queries), chunk_size):
        query_chunk = queries[query_start : query_start + chunk_size]
        best_squared = np.full(len(query_chunk), np.inf, dtype=np.float64)
        best_indices = np.zeros(len(query_chunk), dtype=np.int64)
        for reference_start in range(0, len(references), chunk_size):
            reference_chunk = references[reference_start : reference_start + chunk_size]
            delta = query_chunk[:, None, :] - reference_chunk[None, :, :]
            squared = np.einsum("ijk,ijk->ij", delta, delta)
            local = np.argmin(squared, axis=1)
            local_squared = squared[np.arange(len(query_chunk)), local]
            improve = local_squared < best_squared
            best_squared[improve] = local_squared[improve]
            best_indices[improve] = reference_start + local[improve]
        stop = query_start + len(query_chunk)
        distances[query_start:stop] = np.sqrt(best_squared)
        indices[query_start:stop] = best_indices
    return distances, indices


def _umeyama(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
) -> SimilarityTransform:
    if source.shape != target.shape or len(source) < 3:
        raise ValueError("similarity fit requires paired [N, 3] point sets")
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    if np.linalg.matrix_rank(source_centered) < 2:
        raise ValueError("source alignment geometry is degenerate")
    covariance = target_centered.T @ source_centered / len(source)
    left, singular, right_t = np.linalg.svd(covariance)
    sign = 1.0 if np.linalg.det(left @ right_t) >= 0.0 else -1.0
    correction = np.diag((1.0, 1.0, sign))
    rotation = left @ correction @ right_t
    variance = float(np.mean(np.sum(source_centered**2, axis=1)))
    if variance <= np.finfo(np.float64).eps:
        raise ValueError("source alignment variance is zero")
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("proper similarity fit produced a non-positive scale")
    translation = target_mean - scale * (rotation @ source_mean)
    return SimilarityTransform(
        scale=scale,
        rotation=_matrix3(rotation),
        translation=_vector3(translation),
    )


def _pca_bases(points: NDArray[np.float64]) -> NDArray[np.float64]:
    centered = points - np.mean(points, axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered / len(centered))
    return vectors[:, ::-1]


def _initial_similarity_candidates(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    chunk_size: int,
) -> tuple[_SimilarityCandidate, ...]:
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    source_rms = float(np.sqrt(np.mean(np.sum((source - source_mean) ** 2, axis=1))))
    target_rms = float(np.sqrt(np.mean(np.sum((target - target_mean) ** 2, axis=1))))
    if source_rms <= 0.0 or target_rms <= 0.0:
        raise ValueError("alignment point cloud has zero spatial extent")
    scale = target_rms / source_rms
    source_basis = _pca_bases(source)
    target_basis = _pca_bases(target)
    rotations: list[NDArray[np.float64]] = [np.eye(3, dtype=np.float64)]
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            signed_permutation = np.zeros((3, 3), dtype=np.float64)
            for column, row in enumerate(permutation):
                signed_permutation[row, column] = signs[column]
            rotation = target_basis @ signed_permutation @ source_basis.T
            if np.linalg.det(rotation) > 0.0:
                rotations.append(rotation)
    candidates: list[_SimilarityCandidate] = []
    for rotation in rotations:
        translation = target_mean - scale * (rotation @ source_mean)
        transform = SimilarityTransform(
            scale=scale,
            rotation=_matrix3(rotation),
            translation=_vector3(translation),
        )
        transformed = apply_similarity(source, transform)
        distances, _ = nearest_neighbor(transformed, target, chunk_size)
        candidates.append(_SimilarityCandidate(transform, float(np.mean(distances))))
    return tuple(candidates)


def estimate_proper_similarity(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
    protocol: EvaluationProtocol,
    seed: int,
    *,
    trace: list[dict[str, float]] | None = None,
) -> AlignmentEstimate:
    """Fit Sim(3) with trimmed ICP. Optional diagnostics include initialization."""

    source_sample = deterministic_point_sample(
        source, protocol.alignment_sample_count, seed
    )
    target_sample = deterministic_point_sample(
        target, protocol.alignment_sample_count, seed
    )
    initial = min(
        _initial_similarity_candidates(
            source_sample, target_sample, protocol.nn_chunk_size
        ),
        key=lambda item: item.mean_distance,
    )
    transform = initial.transform
    previous = initial.mean_distance
    converged = False
    iteration_count = 0
    def record_fit(points: NDArray[np.float64], distance: float) -> None:
        if trace is not None:
            reverse, _ = nearest_neighbor(
                target_sample, points, protocol.nn_chunk_size
            )
            trace.append({
                "scale": transform.scale,
                "mean_distance": distance,
                "reference_to_prediction": float(np.mean(reverse)),
            })

    # The updated neighbors are exactly the inputs to the next ICP iteration.
    transformed = apply_similarity(source_sample, transform)
    record_fit(transformed, previous)
    distances, indices = nearest_neighbor(
        transformed, target_sample, protocol.nn_chunk_size
    )
    for iteration in range(1, protocol.alignment_max_iterations + 1):
        keep_count = max(
            3, int(np.ceil(len(distances) * protocol.alignment_trim_fraction))
        )
        keep = np.argsort(distances, kind="stable")[:keep_count]
        transform = _umeyama(source_sample[keep], target_sample[indices[keep]])
        updated = apply_similarity(source_sample, transform)
        distances, indices = nearest_neighbor(
            updated, target_sample, protocol.nn_chunk_size
        )
        mean_distance = float(np.mean(distances))
        record_fit(updated, mean_distance)
        iteration_count = iteration
        if abs(previous - mean_distance) <= protocol.alignment_tolerance * max(
            1.0, previous
        ):
            converged = True
            previous = mean_distance
            break
        previous = mean_distance
    return AlignmentEstimate(
        transform=transform,
        iterations=iteration_count,
        converged=converged,
        mean_distance=previous,
    )


def surface_metrics(
    prediction: NDArray[np.floating],
    reference: NDArray[np.floating],
    threshold: float,
    chunk_size: int,
) -> SurfaceMetrics:
    """Compute strict-threshold P(pred->GT), R(GT->pred), and harmonic F."""

    pred_to_gt, _ = nearest_neighbor(prediction, reference, chunk_size)
    gt_to_pred, _ = nearest_neighbor(reference, prediction, chunk_size)
    precision = float(np.mean(pred_to_gt < threshold))
    recall = float(np.mean(gt_to_pred < threshold))
    denominator = precision + recall
    fscore = 0.0 if denominator == 0.0 else 2.0 * precision * recall / denominator
    return SurfaceMetrics(precision=precision, recall=recall, fscore=fscore)


def estimate_paired_static_similarity(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
    protocol: EvaluationProtocol,
    seed: int,
) -> AlignmentEstimate:
    """Fit one proper Sim(3) to paired static pixels with trimmed least squares.

    Correspondences are fixed before alignment and remain paired when sampled.
    No nearest-neighbor reassignment or object geometry enters this estimator.
    A stable retained set is a fixed point of the trimmed least-squares update;
    the returned mean distance covers all sampled pairs, including trimmed ones.
    """
    source_points = _points(source, "paired static source")
    target_points = _points(target, "paired static target")
    if source_points.shape != target_points.shape or len(source_points) < 3:
        raise ValueError("static correspondences require paired [N, 3], N >= 3")
    # Canonicalize rows jointly; independently sorting clouds destroys pairing.
    joined = np.concatenate((source_points, target_points), axis=1)
    order = np.lexsort(tuple(joined[:, axis] for axis in range(5, -1, -1)))
    if len(order) > protocol.alignment_sample_count:
        selected = np.sort(
            np.random.default_rng(seed).choice(
                len(order), protocol.alignment_sample_count, replace=False
            )
        )
        order = order[selected]
    source_sample, target_sample = source_points[order], target_points[order]

    def fit(indices: NDArray[np.int64]) -> SimilarityTransform:
        first, second = source_sample[indices], target_sample[indices]
        centered_first = first - first.mean(axis=0)
        centered_second = second - second.mean(axis=0)
        if (
            np.linalg.matrix_rank(centered_first) < 2
            or np.linalg.matrix_rank(centered_second) < 2
            or np.linalg.matrix_rank(centered_second.T @ centered_first) < 2
        ):
            raise ValueError("paired static alignment geometry is degenerate")
        return _umeyama(first, second)

    retained = np.arange(len(source_sample), dtype=np.int64)
    transform = fit(retained)
    keep_count = max(
        3, int(np.ceil(len(source_sample) * protocol.alignment_trim_fraction))
    )
    converged = False
    iteration_count = 0
    for iteration in range(1, protocol.alignment_max_iterations + 1):
        iteration_count = iteration
        residuals = np.linalg.norm(
            apply_similarity(source_sample, transform) - target_sample, axis=1
        )
        keep = np.sort(np.argsort(residuals, kind="stable")[:keep_count])
        updated = fit(keep)
        # A fixed inlier set means the exact same least-squares problem is solved.
        # Also allow negligible motion on the fitted source under the pinned tol.
        displacement = np.max(
            np.linalg.norm(
                apply_similarity(source_sample, updated)
                - apply_similarity(source_sample, transform),
                axis=1,
            )
        )
        converged = np.array_equal(keep, retained) or bool(
            displacement <= protocol.alignment_tolerance
        )
        transform, retained = updated, keep
        if converged:
            break
    distances = np.linalg.norm(
        apply_similarity(source_sample, transform) - target_sample, axis=1
    )
    return AlignmentEstimate(
        transform=transform,
        iterations=iteration_count,
        converged=converged,
        mean_distance=float(np.mean(distances)),
    )
