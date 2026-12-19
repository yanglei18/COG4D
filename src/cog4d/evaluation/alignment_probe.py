"""Optional registration probes on frozen points. Never imported by the scorer."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import AlignmentEstimate, EvaluationProtocol, SimilarityTransform
from cog4d.evaluation.geometry import (
    _initial_similarity_candidates,
    _matrix3,
    _umeyama,
    _vector3,
    apply_similarity,
    deterministic_point_sample,
    nearest_neighbor,
)

Points = NDArray[np.float64]


def _sample(points: Points, p: EvaluationProtocol, seed: int) -> Points:
    x = deterministic_point_sample(points, p.alignment_sample_count, seed)
    if len(x) < 3 or np.linalg.matrix_rank(x - x.mean(0)) < 2:
        raise ValueError("Degenerate alignment support")
    return x


def _updates(
    x: Points, y: Points, initial: SimilarityTransform, p: EvaluationProtocol
) -> Iterator[AlignmentEstimate]:
    """Forward-only trimmed ICP with the original stop rule, starting at step 0."""
    fit = initial
    previous = float("inf")
    n = max(3, int(np.ceil(len(x) * p.alignment_trim_fraction)))
    for step in range(p.alignment_max_iterations + 1):
        d, idx = nearest_neighbor(apply_similarity(x, fit), y, p.nn_chunk_size)
        mean = float(d.mean())
        done = step > 0 and abs(previous - mean) <= p.alignment_tolerance * max(
            1.0, previous
        )
        yield AlignmentEstimate(fit, step, done, mean)
        if done or step == p.alignment_max_iterations:
            break
        keep = np.argsort(d, kind="stable")[:n]
        fit = _umeyama(x[keep], y[idx[keep]])
        previous = mean


def _camera(pose: Points) -> tuple[Points, Points]:
    t = np.asarray(pose, dtype=np.float64)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
    ):
        raise ValueError("Expected a finite camera-to-world transform")
    r = t[:3, :3]
    if np.linalg.det(r) <= 0 or not np.allclose(r.T @ r, np.eye(3), atol=1e-4):
        raise ValueError("Expected a proper camera rotation")
    u, _, vt = np.linalg.svd(r)
    return u @ vt, t[:3, 3]


def _rays(points: Points, rotation: Points, center: Points) -> tuple[Points, Points]:
    local = (points - center) @ rotation
    front = local[local[:, 2] > 0]
    radius = np.linalg.norm(front, axis=1)
    if len(front) < 3 or np.linalg.matrix_rank(front) < 2 or np.any(radius <= 0):
        raise ValueError("Insufficient forward static rays")
    return front / radius[:, None], radius


def static_ray_probe(
    source: Points,
    reference: Points,
    source_camera: Points,
    reference_camera: Points,
    protocol: EvaluationProtocol,
    seed: int,
) -> tuple[AlignmentEstimate, AlignmentEstimate]:
    """Return the last ICP state and the state most consistent with static rays.

    Both poses describe the same camera/time in their respective scene frames.
    Estimate scale from static ranges on nearby ray directions. No row indices,
    object poses, object surfaces or surface scores enter the fit. A camera
    prior changes the initialization and hence this is diagnostic only.
    """
    x = _sample(source, protocol, seed)
    y = _sample(reference, protocol, seed)
    a, c = _camera(source_camera)
    b, d = _camera(reference_camera)
    u, r = _rays(x, a, c)
    v, s = _rays(y, b, d)
    angle, j = nearest_neighbor(u, v, protocol.nn_chunk_size)
    keep = np.argsort(angle, kind="stable")[
        : max(3, int(np.ceil(len(u) * protocol.alignment_trim_fraction)))
    ]
    if len(np.unique(j[keep])) < 3:
        raise ValueError("Insufficient distinct static ray matches")
    scale = float(np.median(s[j[keep]] / r[keep]))
    rotation = b @ a.T
    start = SimilarityTransform(
        scale, _matrix3(rotation), _vector3(d - scale * (rotation @ c))
    )
    # Original 3D coordinates at the *fixed*, direction-matched training rays.
    # Sorting and subsampling are independent in the two point clouds.
    src = x[((x - c) @ a)[:, 2] > 0][keep]
    dst = y[((y - d) @ b)[:, 2] > 0][j[keep]]

    def residual(step: AlignmentEstimate) -> float:
        errors = np.linalg.norm(apply_similarity(src, step.transform) - dst, axis=1)
        return float(np.median(errors))

    steps = list(_updates(x, y, start, protocol))
    return steps[-1], min(steps, key=residual)


def _pixel_rays(rays: Points, intrinsic: Points) -> Points:
    """Map rays to a shared pixel plane without moving the original XYZ."""
    k = np.asarray(intrinsic, dtype=np.float64)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 0] <= 0
        or k[1, 1] <= 0
        or k[0, 1] != 0
        or k[1, 0] != 0
    ):
        raise ValueError("Expected finite zero-skew pinhole intrinsics")
    return (rays / rays[:, 2:]) @ k.T


def mutual_ray_fit(
    source: Points,
    reference: Points,
    source_camera: Points,
    reference_camera: Points,
    protocol: EvaluationProtocol,
    seed: int,
    *,
    pixel_intrinsics: tuple[Points, Points] | None = None,
) -> AlignmentEstimate:
    """Experimental static Sim(3) fit for two clouds sharing a camera view.

    Match directions once in the common camera frame. Reciprocal neighbors
    prevent dense patches from repeatedly voting for a single sparse point.
    Reject depth discontinuities by log range ratio, then trim residuals on
    these *fixed* pairs. The mean distance refers to all retained pairs
    before residual trimming, not the official ICP objective.
    For two pointmaps of the same image with different effective intrinsics,
    pass (source_K, reference_K) on the same full-frame pixel grid. This
    changes only pair selection. Never use arbitrary cameras or crops.
    """
    x = _sample(source, protocol, seed)
    y = _sample(reference, protocol, seed)
    a, c = _camera(source_camera)
    b, d = _camera(reference_camera)
    u, r = _rays(x, a, c)
    v, s = _rays(y, b, d)
    # Equivalent to a one-degree angular gate around the optical axis.
    cutoff = 2 * np.sin(np.pi / 360)
    if pixel_intrinsics is not None:
        pred_k, ref_k = pixel_intrinsics
        u = _pixel_rays(u, pred_k)
        v = _pixel_rays(v, ref_k)
        cutoff *= min(pred_k[0, 0], pred_k[1, 1], ref_k[0, 0], ref_k[1, 1])
    distance, j = nearest_neighbor(u, v, protocol.nn_chunk_size)
    _, reverse = nearest_neighbor(v, u, protocol.nn_chunk_size)
    valid = (reverse[j] == np.arange(len(u))) & (distance <= cutoff)
    k = np.flatnonzero(valid)
    minimum = max(6, int(np.ceil(0.05 * min(len(u), len(v)))))
    if len(k) < minimum:
        raise ValueError("Insufficient reciprocal static rays")
    ratio = np.log(s[j[k]]) - np.log(r[k])
    deviation = np.abs(ratio - np.median(ratio))
    # A depth translation changes the range ratio even on correct pairs.
    # In pixel space admit moderate variation before robust XYZ refinement.
    floor = float(np.log(1.2)) if pixel_intrinsics is not None else 1e-8
    k = k[deviation <= max(floor, 3 * 1.4826 * float(np.median(deviation)))]
    if len(k) < minimum:
        raise ValueError("Insufficient consistent static ranges")
    src = x[((x - c) @ a)[:, 2] > 0][k]
    dst = y[((y - d) @ b)[:, 2] > 0][j[k]]
    count = max(minimum, int(np.ceil(len(k) * protocol.alignment_trim_fraction)))
    keep = np.arange(len(k))
    for step in range(1, protocol.alignment_max_iterations + 1):
        if np.linalg.matrix_rank(dst[keep] - dst[keep].mean(0)) < 2:
            raise ValueError("Degenerate reciprocal static target")
        fit = _umeyama(src[keep], dst[keep])
        errors = np.linalg.norm(apply_similarity(src, fit) - dst, axis=1)
        selected = np.sort(np.argsort(errors, kind="stable")[:count])
        done = (
            np.array_equal(selected, keep)
            or float(errors.max()) <= protocol.alignment_tolerance
        )
        if done or step == protocol.alignment_max_iterations:
            return AlignmentEstimate(fit, step, done, float(errors.mean()))
        keep = selected
    raise ValueError("Expected a positive iteration budget")


def camera_static_fit(
    source: Points,
    reference: Points,
    source_camera: Points,
    reference_camera: Points,
    protocol: EvaluationProtocol,
    seed: int,
) -> AlignmentEstimate:
    """Camera initialization alone, with no early rollback."""
    return static_ray_probe(
        source, reference, source_camera, reference_camera, protocol, seed
    )[0]


def guarded_object_fit(
    source: Points, reference: Points, protocol: EvaluationProtocol, seed: int
) -> tuple[AlignmentEstimate, AlignmentEstimate]:
    """Return raw and guarded steps on the *same* forward ICP trajectory.

    A major contraction with deteriorating reverse distance is a warning that
    a local patch is explaining the whole object. Only for such fits, recover
    the step that minimized the worse of the two relative mean distances.
    A recovered earlier step is explicitly unconverged. No thresholded metric
    or neighboring observation is used for the decision.
    """
    x = _sample(source, protocol, seed)
    y = _sample(reference, protocol, seed)
    initial = min(
        _initial_similarity_candidates(x, y, protocol.nn_chunk_size),
        key=lambda c: c.mean_distance,
    ).transform
    steps = list(_updates(x, y, initial, protocol))
    last = steps[-1]
    if last.transform.scale >= 0.5 * initial.scale:
        return last, last

    def reverse(step: AlignmentEstimate) -> float:
        return float(
            nearest_neighbor(
                y, apply_similarity(x, step.transform), protocol.nn_chunk_size
            )[0].mean()
        )

    first = steps[0]
    backward = reverse(first)
    if reverse(last) <= backward:
        return last, last
    eps = np.finfo(np.float64).eps

    def cost(step: AlignmentEstimate) -> float:
        return max(
            step.mean_distance / max(eps, first.mean_distance),
            reverse(step) / max(eps, backward),
        )

    return last, min(
        (fit for fit in steps if fit.transform.scale >= 0.5 * initial.scale), key=cost
    )
