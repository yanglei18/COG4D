"""Prediction-only visibility against frozen dense-ray reference support.

Distances are metres and depth is camera Z. No GT proximity is used here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np


class VisibilityReason(IntEnum):
    INVALID_POINT = 0
    BEHIND_CAMERA = 1
    UNKNOWN_RAY = 2
    INVALID_DEPTH = 3
    SELF_OCCLUDED = 4
    EXTERNAL_OCCLUDED = 5
    REFERENCE_SUPPORT_GAP = 6
    SUPPORTED = 7
    EMPTY_SPACE = 8
    LABEL_CONFLICT = 9
    NO_MESH_HIT = 10
    UNKNOWN_LABEL = 11


@dataclass(frozen=True)
class VisibilityResult:
    keep: np.ndarray
    reasons: np.ndarray
    stats: dict[str, Any]


def _first_hits(
    vertices: np.ndarray, faces: np.ndarray, rays: np.ndarray
) -> tuple[np.ndarray, str]:
    """Ray parameter with NON-normalized directions (camera local z=1).

    The bounded NumPy implementation is for small synthetic fixtures only. Large
    inputs require Open3D rather than silently taking an unbounded quadratic path.
    """
    try:
        import open3d as o3d
    except ImportError:
        if len(faces) > 2048 or len(faces) * len(rays) > 2_000_000:
            raise RuntimeError(
                "Open3D CPU ray casting required for this mesh"
            ) from None
        hits = np.full(len(rays), np.inf)
        triangles = vertices[faces]
        edge1 = triangles[:, 1] - triangles[:, 0]
        edge2 = triangles[:, 2] - triangles[:, 0]
        for i, ray in enumerate(rays):
            h = np.cross(np.broadcast_to(ray[3:], edge2.shape), edge2)
            determinant = np.einsum("ij,ij->i", edge1, h)
            good = np.abs(determinant) > 1e-12
            inv = np.divide(
                1.0, determinant, out=np.zeros_like(determinant), where=good
            )
            s = ray[:3] - triangles[:, 0]
            u = inv * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, edge1)
            v = inv * (q @ ray[3:])
            t = inv * np.einsum("ij,ij->i", edge2, q)
            good &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
            if np.any(good):
                hits[i] = t[good].min()
        return hits, "numpy_small_mesh"
    scene = o3d.t.geometry.RaycastingScene()
    if len(faces):
        scene.add_triangles(
            o3d.core.Tensor(vertices.astype(np.float32)),
            o3d.core.Tensor(faces.astype(np.uint32)),
        )
    hits = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
    return np.asarray(hits, dtype=np.float64), "open3d_cpu"


def _native_cells(
    xy: np.ndarray,
    usable: np.ndarray,
    interior: np.ndarray,
    evidence: dict[str, Any] | None,
    depth_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collapse only reliable rectangular copies of one native measurement.

    A representative is an actual pixel nearest the depth median, with stable
    row-major ties. Disconnected copies, mixed labels/support, unreliable depth,
    and depth spread above the frozen occlusion tolerance are rejected.
    """
    height, width = usable.shape
    flat = np.flatnonzero(usable)
    _, groups, counts = np.unique(
        xy.reshape(-1, 2)[flat], axis=0, return_inverse=True, return_counts=True
    )
    size = len(counts)
    rr, cc = flat // width, flat % width
    low_r, low_c = np.full(size, height), np.full(size, width)
    high_r, high_c = np.full(size, -1), np.full(size, -1)
    np.minimum.at(low_r, groups, rr)
    np.minimum.at(low_c, groups, cc)
    np.maximum.at(high_r, groups, rr)
    np.maximum.at(high_c, groups, cc)
    good = counts == (high_r - low_r + 1) * (high_c - low_c + 1)
    all_interior = np.ones(size, bool)
    np.logical_and.at(all_interior, groups, interior.ravel()[flat])
    good &= all_interior
    representative = np.full(size, height * width, np.int64)
    np.minimum.at(representative, groups, flat)
    if evidence is None:
        good &= counts == 1
    else:
        depth = np.asarray(evidence["depth_m"]).ravel()[flat]
        reliable = np.asarray(evidence["valid"]).ravel()[flat].astype(bool)
        reliable &= np.isfinite(depth) & (depth > 0)
        consistent = np.ones(size, bool)
        np.logical_and.at(consistent, groups, reliable)
        minimum, maximum = np.full(size, np.inf), np.full(size, -np.inf)
        np.minimum.at(minimum, groups, depth)
        np.maximum.at(maximum, groups, depth)
        consistent &= maximum - minimum <= depth_tolerance
        for key in ("labels", "support_labels"):
            values = np.asarray(evidence[key]).ravel()[flat]
            minimum, maximum = np.full(size, np.inf), np.full(size, -np.inf)
            np.minimum.at(minimum, groups, values)
            np.maximum.at(maximum, groups, values)
            consistent &= minimum == maximum
        good &= (counts == 1) | consistent
        order = np.lexsort((flat, depth, groups))
        starts = np.cumsum(counts) - counts
        median = (
            depth[order[starts + (counts - 1) // 2]]
            + depth[order[starts + counts // 2]]
        ) / 2
        distance = np.abs(depth - median[groups])
        # Rounded ties eliminate insignificant subtraction noise at an even median.
        order = np.lexsort((flat, np.round(distance, 12), groups))
        representative = flat[order[starts]]
    ids = np.flatnonzero(good)
    low_r, low_c, high_r, high_c = (a[ids] for a in (low_r, low_c, high_r, high_c))
    mid_r, mid_c = (low_r + high_r) // 2, (low_c + high_c) // 2
    dx = (xy[mid_r, high_c + 1] - xy[mid_r, low_c - 1]) / 2
    dy = (xy[high_r + 1, mid_c] - xy[low_r - 1, mid_c]) / 2
    basis = np.stack((dx, dy), axis=2)
    representative = representative[ids]
    bounds = np.stack((low_r, low_c, high_r, high_c), axis=1)
    return representative // width, representative % width, basis, bounds


def _build_ray_index(
    rays: np.ndarray,
    valid: np.ndarray,
    radius: float,
    evidence: dict[str, Any] | None = None,
    depth_tolerance: float = 0.0,
) -> dict[str, Any] | None:
    height, width = valid.shape
    if height < 3 or width < 3:
        return None
    usable = valid & np.isfinite(rays).all(axis=2) & (rays[..., 2] > 0)
    xy = np.divide(
        rays[..., :2],
        rays[..., 2, None],
        out=np.zeros_like(rays[..., :2]),
        where=usable[..., None],
    )
    interior = np.zeros_like(usable)
    interior[1:-1, 1:-1] = (
        usable[1:-1, 1:-1]
        & usable[:-2, 1:-1]
        & usable[2:, 1:-1]
        & usable[1:-1, :-2]
        & usable[1:-1, 2:]
    )
    rows, cols = np.nonzero(interior)
    if not len(rows):
        return None
    repeated = np.any(
        usable[:, 1:] & usable[:, :-1] & np.all(xy[:, 1:] == xy[:, :-1], axis=2)
    ) or np.any(usable[1:] & usable[:-1] & np.all(xy[1:] == xy[:-1], axis=2))
    if repeated:
        rows, cols, basis, bounds = _native_cells(
            xy, usable, interior, evidence, depth_tolerance
        )
    else:
        dx = (xy[rows, cols + 1] - xy[rows, cols - 1]) / 2
        dy = (xy[rows + 1, cols] - xy[rows - 1, cols]) / 2
        basis = np.stack((dx, dy), axis=2)
        bounds = np.stack((rows, cols, rows, cols), axis=1)
    good = np.abs(np.linalg.det(basis)) > 1e-14
    rows, cols, basis = rows[good], cols[good], basis[good]
    bounds = bounds[good]
    if not len(rows):
        return None
    inverse = np.linalg.inv(basis)
    centers = xy[rows, cols]
    cell_size = float(np.linalg.norm(basis, axis=(1, 2)).max() * radius)
    index = {
        "rows": rows,
        "cols": cols,
        "inverse": inverse,
        "centers": centers,
        "cell_size": cell_size,
        "bounds": bounds,
    }
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        pass
    else:
        index["tree"] = cKDTree(centers)
        return index
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, cell in enumerate(np.floor(centers / cell_size).astype(np.int64)):
        buckets.setdefault((int(cell[0]), int(cell[1])), []).append(i)
    index["buckets"] = buckets
    return index


def _lookup_pixels(
    rays: np.ndarray,
    valid: np.ndarray,
    queries: np.ndarray,
    radius: float,
    cache: dict[str, Any] | None = None,
    *,
    evidence: dict[str, Any] | None = None,
    depth_tolerance: float = 0.0,
) -> np.ndarray:
    """Invert dense directions using local pixel footprints, never a fitted K.

    Require all four immediate neighbours: borders and holes remain unknown. A
    dense direction index finds footprints; disconnected overlaps and exact nearest
    pixel ties are rejected. Reliable nearest-resize copies are grouped into one
    native cell; radius is measured in effective native-cell pixels. The optional
    cache belongs to one frozen view, and is invalidated by array replacement or
    content change, including in-place edits (digest checks use the original data).
    """
    import hashlib

    answer = np.full(len(queries), -1, dtype=np.int64)
    if cache is None:
        index = _build_ray_index(rays, valid, radius, evidence, depth_tolerance)
    else:
        signature = (
            rays.shape,
            radius,
            hashlib.sha256(np.ascontiguousarray(rays).view(np.uint8)).digest(),
            hashlib.sha256(np.ascontiguousarray(valid).view(np.uint8)).digest(),
            depth_tolerance,
            tuple(
                hashlib.sha256(
                    np.ascontiguousarray(evidence[key]).view(np.uint8)
                ).digest()
                for key in ("depth_m", "valid", "labels", "support_labels")
            )
            if evidence is not None
            else None,
        )
        if cache.get("signature") != signature:
            cache.clear()
            cache["signature"] = signature
            cache["index"] = _build_ray_index(
                rays, valid, radius, evidence, depth_tolerance
            )
        index = cache["index"]
    if index is None:
        return answer
    rows, cols = index["rows"], index["cols"]
    centers, inverse = index["centers"], index["inverse"]
    cell_size = index["cell_size"]
    tree = index.get("tree")
    nearby = tree.query_ball_point(queries, cell_size) if tree is not None else None
    for i, query in enumerate(queries):
        if nearby is not None:
            candidates = nearby[i]
        else:
            cell = np.floor(query / cell_size).astype(np.int64)
            candidates = [
                j
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                for j in index["buckets"].get(
                    (int(cell[0]) + dr, int(cell[1]) + dc), []
                )
            ]
        if not candidates:
            continue
        ids = np.asarray(candidates)
        offsets = np.einsum("nij,nj->ni", inverse[ids], query - centers[ids])
        distances = np.linalg.norm(offsets, axis=1)
        inside = distances <= radius + 1e-10
        ids, distances = ids[inside], distances[inside]
        if not len(ids):
            continue
        best = int(np.argmin(distances))
        chosen = ids[best]
        bounds = index["bounds"]
        disconnected = (
            (bounds[ids, 0] > bounds[chosen, 2] + 1)
            | (bounds[chosen, 0] > bounds[ids, 2] + 1)
            | (bounds[ids, 1] > bounds[chosen, 3] + 1)
            | (bounds[chosen, 1] > bounds[ids, 3] + 1)
        )
        if (
            np.any(disconnected)
            or np.count_nonzero(
                np.isclose(distances, distances[best], atol=1e-9, rtol=0)
            )
            > 1
        ):
            continue
        answer[i] = rows[chosen] * valid.shape[1] + cols[chosen]
    return answer


def classify_visibility(
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    views: Sequence[dict[str, Any]],
    object_label: int,
    *,
    occlusion_tolerance_m: float,
    self_tolerance_m: float,
    ray_radius_pixels: float,
) -> VisibilityResult:
    """Classify fixed prediction samples; keep the OR of all camera evidence."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces_input = np.asarray(faces)
    points = np.asarray(points, dtype=np.float64)
    for name, array in (
        ("vertices", vertices),
        ("points", points),
        ("faces", faces_input),
    ):
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError(f"{name} must have shape (N, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("mesh vertices must be finite")
    if not np.issubdtype(faces_input.dtype, np.integer):
        raise ValueError("faces must contain integer vertex indices")
    faces = faces_input.astype(np.int64)
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("face index outside vertices")
    if object_label not in (1, 2):
        raise ValueError("object_label must be 1 or 2")
    for value in (occlusion_tolerance_m, self_tolerance_m, ray_radius_pixels):
        if not np.isfinite(value) or value < 0:
            raise ValueError("visibility tolerances must be finite and nonnegative")
    if ray_radius_pixels <= 0 or ray_radius_pixels > 1:
        raise ValueError("ray_radius_pixels must be in (0, 1]")
    reasons = np.full(
        (len(points), len(views)), VisibilityReason.INVALID_POINT, np.uint8
    )
    finite = np.isfinite(points).all(axis=1)
    backends: set[str] = set()
    for column, view in enumerate(views):
        transform = np.asarray(view["camera_to_anchor"], dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("camera_to_anchor must be finite 4x4")
        rotation = transform[:3, :3]
        if not (
            np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7)
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)
        ):
            raise ValueError("camera_to_anchor must be rigid; coordinates are metres")
        dense = np.asarray(view["rays"], dtype=np.float64)
        depth = np.asarray(view["depth_m"], dtype=np.float64)
        if depth.ndim != 2 or dense.shape != (*depth.shape, 3):
            raise ValueError("dense rays and depth shape mismatch")
        arrays = {
            key: np.asarray(view[key])
            for key in ("ray_valid", "valid", "labels", "support_labels")
        }
        if any(array.shape != depth.shape for array in arrays.values()):
            raise ValueError("view masks must match depth shape")
        local = (points - transform[:3, 3]) @ rotation
        reasons[finite, column] = VisibilityReason.BEHIND_CAMERA
        selected = np.flatnonzero(finite & (local[:, 2] > 0))
        reasons[selected, column] = VisibilityReason.UNKNOWN_RAY
        if not len(selected):
            continue
        pixel = _lookup_pixels(
            dense,
            arrays["ray_valid"].astype(bool),
            local[selected, :2] / local[selected, 2, None],
            ray_radius_pixels,
            view.setdefault("_visibility_ray_index", {}),
            evidence=view,
            depth_tolerance=occlusion_tolerance_m,
        )
        selected, pixel = selected[pixel >= 0], pixel[pixel >= 0]
        if not len(selected):
            continue
        directions = local[selected] / local[selected, 2, None]
        cast = np.concatenate(
            (
                np.broadcast_to(transform[:3, 3], directions.shape),
                directions @ rotation.T,
            ),
            axis=1,
        )
        hit, backend = _first_hits(vertices, faces, cast)
        backends.add(backend)
        reasons[selected, column] = VisibilityReason.NO_MESH_HIT
        has_hit = np.isfinite(hit)
        hidden = has_hit & (hit < local[selected, 2] - self_tolerance_m)
        reasons[selected[hidden], column] = VisibilityReason.SELF_OCCLUDED
        visible = has_hit & ~hidden
        selected, pixel = selected[visible], pixel[visible]
        reasons[selected, column] = VisibilityReason.INVALID_DEPTH
        measured = depth.ravel()[pixel]
        reliable = arrays["valid"].ravel()[pixel].astype(bool)
        reliable &= np.isfinite(measured) & (measured > 0)
        selected, pixel, measured = (
            selected[reliable],
            pixel[reliable],
            measured[reliable],
        )
        delta = local[selected, 2] - measured
        reasons[selected, column] = VisibilityReason.EXTERNAL_OCCLUDED
        empty = delta < -occlusion_tolerance_m
        reasons[selected[empty], column] = VisibilityReason.EMPTY_SPACE
        surface = np.abs(delta) <= occlusion_tolerance_m
        selected, pixel = selected[surface], pixel[surface]
        label = arrays["labels"].ravel()[pixel]
        support = arrays["support_labels"].ravel()[pixel]
        reasons[selected, column] = VisibilityReason.UNKNOWN_LABEL
        known = np.isin(label, [0, 1, 2])
        reasons[selected[known & (label != object_label)], column] = (
            VisibilityReason.LABEL_CONFLICT
        )
        target = label == object_label
        reasons[selected[target], column] = VisibilityReason.REFERENCE_SUPPORT_GAP
        reasons[selected[target & (support == object_label)], column] = (
            VisibilityReason.SUPPORTED
        )
    supported = reasons == VisibilityReason.SUPPORTED
    conflict = np.isin(
        reasons, [VisibilityReason.EMPTY_SPACE, VisibilityReason.LABEL_CONFLICT]
    )
    keep = np.any(supported | conflict, axis=1)
    cross = np.any(supported, axis=1) & np.any(conflict, axis=1)
    stats: dict[str, Any] = {
        "sample_count": len(points),
        "keep_count": int(keep.sum()),
        "keep_fraction": float(keep.mean()) if len(keep) else 0.0,
        "empty": not bool(keep.any()),
        "small_sample": int(keep.sum()) < 3,
        "cross_view_conflict_count": int(cross.sum()),
        "cross_view_conflict_fraction": float(cross.mean()) if len(cross) else 0.0,
        "reason_codes": {
            reason.name.lower(): int(reason) for reason in VisibilityReason
        },
        "reason_counts": {
            reason.name.lower(): int((reasons == reason).sum())
            for reason in VisibilityReason
        },
        "per_camera": [
            {
                "camera_id": str(view["camera_id"]),
                "reason_counts": {
                    reason.name.lower(): int((reasons[:, i] == reason).sum())
                    for reason in VisibilityReason
                },
            }
            for i, view in enumerate(views)
        ],
        "raycast_backends": sorted(backends),
        "depth_convention": "camera_z_metres",
        "projection_rule": "native_duplicate_cell_v1",
        "ray_radius_units": "effective_native_cell_pixels",
        "duplicate_depth_consistency_m": float(occlusion_tolerance_m),
    }
    return VisibilityResult(keep=keep, reasons=reasons, stats=stats)
