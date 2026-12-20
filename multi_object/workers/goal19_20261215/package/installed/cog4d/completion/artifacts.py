"""Validation and atomic commit helpers for canonical object meshes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.identifiers import validate_path_component
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.io.mesh import write_mesh_ply


def validate_mesh(
    vertices: NDArray[np.floating[Any]],
    faces: NDArray[np.integer[Any]],
    *,
    min_vertices: int = 4,
    min_faces: int = 4,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Validate finite, indexed, non-collapsed triangular geometry."""

    vertex_array = np.asarray(vertices, dtype=np.float32)
    face_array = np.asarray(faces, dtype=np.int64)
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise ValueError(f"vertices must have shape [N,3], got {vertex_array.shape}")
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise ValueError(f"faces must have shape [F,3], got {face_array.shape}")
    if len(vertex_array) < min_vertices or len(face_array) < min_faces:
        raise ValueError(
            f"mesh is too small: vertices={len(vertex_array)} faces={len(face_array)}"
        )
    if not np.isfinite(vertex_array).all():
        raise ValueError("mesh vertices contain NaN or infinity")
    if face_array.min() < 0 or face_array.max() >= len(vertex_array):
        raise ValueError("mesh face indices are outside the vertex array")
    bounds = np.ptp(vertex_array, axis=0)
    if int(np.count_nonzero(bounds > 1e-8)) < 2:
        raise ValueError("mesh bounds are degenerate")

    triangles = vertex_array[face_array]
    doubled_area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    if not np.any(doubled_area > 1e-10):
        raise ValueError("all mesh faces are degenerate")
    return vertex_array, face_array


def commit_canonical_mesh(
    output_root: Path,
    *,
    track_uid: str,
    vertices: NDArray[np.floating[Any]],
    faces: NDArray[np.integer[Any]],
    colors: NDArray[np.generic] | None,
    metadata: Mapping[str, Any],
    min_vertices: int = 4,
    min_faces: int = 4,
) -> dict[str, Any]:
    """Commit one validated mesh and its provenance metadata for a track."""

    vertex_array, face_array = validate_mesh(
        vertices,
        faces,
        min_vertices=min_vertices,
        min_faces=min_faces,
    )
    validate_path_component(track_uid, "track_uid")
    track_root = output_root / "objects" / track_uid
    mesh_path = track_root / "canonical.ply"
    metadata_path = track_root / "canonical.json"
    write_mesh_ply(mesh_path, vertex_array, face_array, colors)

    relative_mesh = mesh_path.relative_to(output_root).as_posix()
    payload: dict[str, Any] = {
        "schema_version": "cog4d_canonical_object_v1",
        "track_uid": track_uid,
        "status": "success",
        "mesh": {
            "path": relative_mesh,
            "sha256": sha256_file(mesh_path),
            "size_bytes": mesh_path.stat().st_size,
        },
        "vertex_count": int(len(vertex_array)),
        "face_count": int(len(face_array)),
        "bounds_min": vertex_array.min(axis=0).astype(float).tolist(),
        "bounds_max": vertex_array.max(axis=0).astype(float).tolist(),
        "backend_metadata": dict(metadata),
    }
    atomic_write_json(metadata_path, payload)
    payload["metadata"] = {
        "path": metadata_path.relative_to(output_root).as_posix(),
        "sha256": sha256_file(metadata_path),
        "size_bytes": metadata_path.stat().st_size,
    }
    return payload
