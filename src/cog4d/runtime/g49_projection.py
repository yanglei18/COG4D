"""Reduce full-frame array traffic for the frozen G49 correspondence stage."""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

_DLT_SHA256 = "0f103d7f26c8d939b2b0d461cf958524340ee20870ab1d092b3a3a3e23680da8"
_MASK_SHA256 = "95a7a6f98e08eb4115cbcc7d489b2a3f98eab4fd569e5502a92b4900396ad959"
_EPSILON = 1e-8
_RENDERER_SHA256 = "ec7137d6bd0072a744ed83818e365477141060ad71081b36e97e0f8d061e3669"


def _supported(points: Any) -> bool:
    return (
        type(points) is np.ndarray
        and points.ndim == 3
        and points.shape[2] == 3
        and points.dtype in (np.float32, np.float64)
    )


def _finite(points: NDArray[Any]) -> NDArray[np.bool_]:
    mask = np.isfinite(points[..., 0])
    mask &= np.isfinite(points[..., 1])
    mask &= np.isfinite(points[..., 2])
    return mask


def _projection(
    pointmap: NDArray[Any], valid: NDArray[np.bool_], max_points: int
) -> NDArray[np.float64]:
    valid &= _finite(pointmap)
    # np.where uses C order. Delay materializing both coordinates until sampling.
    indices = np.flatnonzero(valid)
    if len(indices) < 6:
        raise ValueError("projection estimation requires at least six valid points")
    if max_points > 0 and len(indices) > max_points:
        step = max(1, int(np.ceil(len(indices) / max_points)))
        indices = indices[::step][:max_points]
    rows, columns = np.divmod(indices, pointmap.shape[1])
    world = np.asarray(pointmap[rows, columns], dtype=np.float64)
    # Keep the frozen DLT system and singular-vector convention verbatim.
    homogeneous = np.concatenate(
        [world, np.ones((len(world), 1), dtype=np.float64)], axis=1
    )
    u_values = columns.astype(np.float64)
    v_values = rows.astype(np.float64)
    system = np.zeros((2 * len(world), 12), dtype=np.float64)
    system[0::2, 0:4] = homogeneous
    system[0::2, 8:12] = -u_values[:, None] * homogeneous
    system[1::2, 4:8] = homogeneous
    system[1::2, 8:12] = -v_values[:, None] * homogeneous
    _, _, right_transpose = np.linalg.svd(system, full_matrices=False)
    projection = right_transpose[-1].reshape(3, 4)
    norm = float(np.linalg.norm(projection))
    if norm <= _EPSILON:
        raise ValueError("projection estimation returned a degenerate matrix")
    return np.asarray(projection / norm, dtype=np.float64)


@contextmanager
def accelerated_projection(stage: Any) -> Iterator[None]:
    """Patch only the two stage-local bindings for one match process."""
    original_dlt = stage.estimate_projection_dlt
    original_mask = stage._scene_support_mask
    for function, expected in (
        (original_dlt, _DLT_SHA256),
        (original_mask, _MASK_SHA256),
    ):
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError):
            source = ""
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            yield
            return

    def support(scene: Any, *, min_confidence: float) -> NDArray[np.bool_]:
        points = scene.world_points
        confidence = scene.confidence
        if (
            not _supported(points)
            or type(confidence) is not np.ndarray
            or confidence.shape != points.shape[:2]
            or confidence.dtype not in (np.float32, np.float64)
        ):
            return original_mask(scene, min_confidence=min_confidence)
        mask = _finite(points)
        mask &= np.isfinite(confidence)
        mask &= confidence >= min_confidence
        return mask

    def estimate(
        world_pointmap: Any, validity: Any, *, max_points: int = 30_000
    ) -> NDArray[np.float64]:
        if (
            not _supported(world_pointmap)
            or type(validity) is not np.ndarray
            or validity.dtype != np.bool_
            or validity.shape != world_pointmap.shape[:2]
            or np.may_share_memory(world_pointmap, validity)
        ):
            return original_dlt(world_pointmap, validity, max_points=max_points)
        return _projection(world_pointmap, validity, max_points)

    try:
        stage.estimate_projection_dlt = estimate
        stage._scene_support_mask = support
        yield
    finally:
        stage.estimate_projection_dlt = original_dlt
        stage._scene_support_mask = original_mask


def _splat(
    projected: NDArray[np.float64],
    box: tuple[int, int, int, int],
    chunk_size: int,
) -> NDArray[np.int32]:
    """Resolve the radius-one center grid and its one-pixel halo."""
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    shape = (h + 2, w + 2)
    depth = np.full(shape, np.inf)
    winner = np.full(shape, len(projected), dtype=np.int32)
    depths, winners = depth.ravel(), winner.ravel()
    for start in range(0, len(projected), chunk_size):
        a, b, z = projected[start : start + chunk_size].T
        # Test bounds before casting. NaN and infinite quotients are outside.
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            u = np.rint(a / z)
            v = np.rint(b / z)
        inside = (z > _EPSILON) & np.isfinite(z)
        inside &= (u >= x - 1) & (u <= right) & (v >= y - 1) & (v <= bottom)
        indices = np.flatnonzero(inside)
        if not indices.size:
            continue
        cells = (v[indices].astype(np.intp) - y + 1) * (w + 2)
        cells += u[indices].astype(np.intp) - x + 1
        values = z[indices]
        # Earlier chunks always win ties. Only a strictly closer sample
        # can displace the incumbent, then lowest original index wins.
        closer = values < depths[cells]
        np.minimum.at(depths, cells, values)
        closer &= values == depths[cells]
        changed = cells[closer]
        winners[changed] = len(projected)
        np.minimum.at(winners, changed, indices[closer] + start)

    # Lexicographic minimum is associative, so two 1D passes suffice.
    for axis in (1, 0):
        ds = np.lib.stride_tricks.sliding_window_view(depth, 3, axis=axis)
        ids = np.lib.stride_tricks.sliding_window_view(winner, 3, axis=axis)
        depth, winner = ds[..., 0].copy(), ids[..., 0].copy()
        for k in (1, 2):
            d, i = ds[..., k], ids[..., k]
            take = (d < depth) | ((d == depth) & (i < winner))
            np.copyto(depth, d, where=take)
            np.copyto(winner, i, where=take)
    winner[winner == len(projected)] = -1
    return winner


@contextmanager
def accelerated_rendering(rendering: Any) -> Iterator[None]:
    """Preserve global BLAS shape and division order at half-pixel ties."""
    # A zipimport path inside a wheel is not a filesystem path. Hash raw
    # bytes from the loader, preserving the frozen file's exact line endings.
    try:
        filename = rendering.__file__
        get_data = getattr(getattr(rendering, "__loader__", None), "get_data", None)
        source = get_data(filename) if get_data else Path(filename).read_bytes()
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        source = None
    if (
        not isinstance(source, bytes)
        or hashlib.sha256(source).hexdigest() != _RENDERER_SHA256
    ):
        yield
        return
    original = rendering._render_points
    original_candidate = rendering.CandidateRenderer._render_candidate

    def candidate(renderer: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_candidate(renderer, *args, **kwargs)
        # The frozen constructor validates the indices and makes a private
        # copy. Keep only the renderer's immutable array across pending views.
        if result is not None and not renderer.canonical_points.flags.writeable:
            object.__setattr__(result, "canonical_points", renderer.canonical_points)
        return result

    def render(
        points: Any,
        colors: Any,
        projection: Any,
        *,
        width: int,
        height: int,
        splat_radius: int,
        crop_box: Any = None,
        chunk_size: int = 131_072,
    ) -> Any:
        box = (0, 0, width, height) if crop_box is None else crop_box
        if not (
            type(splat_radius) is int
            and splat_radius == 1
            and type(chunk_size) is int
            and chunk_size > 0
            and type(box) is tuple
            and len(box) == 4
            and all(type(i) is int for i in box)
            and 0 <= box[0] < box[2] <= width < 2**31
            and 0 <= box[1] < box[3] <= height < 2**31
            and type(points) is np.ndarray
            and points.dtype == np.float64
            and points.ndim == 2
            and points.shape[1] == 3
            and 0 < len(points) < 2**31
            and type(colors) is np.ndarray
            and colors.shape == points.shape
            and colors.dtype == np.uint8
            and type(projection) is np.ndarray
            and projection.dtype == np.float64
            and projection.shape == (3, 4)
        ):
            return original(
                points,
                colors,
                projection,
                width=width,
                height=height,
                splat_radius=splat_radius,
                crop_box=crop_box,
                chunk_size=chunk_size,
            )
        homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        projected = homogeneous @ projection.T
        del homogeneous
        z = projected[:, 2]
        # With a strict nonnegative majority even nanmedian cannot be negative.
        if np.count_nonzero(z >= 0) <= len(z) // 2 and np.nanmedian(z) < 0:
            np.negative(projected, out=projected)
        indices = _splat(projected, box, chunk_size)
        image = np.zeros((*indices.shape, 3), dtype=np.uint8)
        occupied = indices >= 0
        image[occupied] = colors[indices[occupied]]
        return image, indices

    try:
        rendering._render_points = render
        rendering.CandidateRenderer._render_candidate = candidate
        yield
    finally:
        rendering.CandidateRenderer._render_candidate = original_candidate
        rendering._render_points = original
