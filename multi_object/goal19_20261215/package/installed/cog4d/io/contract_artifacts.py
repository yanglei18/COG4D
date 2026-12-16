"""Persist runtime arrays as hash-indexed contract artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.geometry import (
    ArrayArtifact,
    CoordinateMetadata,
    FileArtifact,
    PointCloudArtifact,
)
from cog4d.io.artifacts import (
    atomic_write_json,
    safe_artifact_path,
    sha256_file,
    write_npy,
)
from cog4d.io.mesh import write_point_cloud_ply


def _relative(root: Path, path: Path) -> str:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise ValueError(f"Artifact must be inside output root: {resolved_path}")
    return resolved_path.relative_to(resolved_root).as_posix()


def array_artifact(
    output_root: Path,
    relative_path: str,
    array: NDArray[Any],
) -> ArrayArtifact:
    path = safe_artifact_path(output_root, relative_path)
    value = np.asarray(array)
    digest = write_npy(path, value)
    return ArrayArtifact(
        path=_relative(output_root, path),
        sha256=digest,
        shape=tuple(int(item) for item in value.shape),
        dtype=value.dtype.str,
    )


def point_cloud_artifact(
    output_root: Path,
    relative_path: str,
    points: NDArray[np.floating[Any]],
    coordinate: CoordinateMetadata,
    colors: NDArray[np.generic] | None = None,
) -> PointCloudArtifact:
    path = safe_artifact_path(output_root, relative_path)
    value = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    write_point_cloud_ply(path, value, colors)
    return PointCloudArtifact(
        path=_relative(output_root, path),
        sha256=sha256_file(path),
        point_count=int(len(value)),
        dtype=value.dtype.str,
        coordinate=coordinate,
        color_format="rgb_uint8" if colors is not None else None,
    )


def json_contract_artifact(
    output_root: Path,
    relative_path: str,
    payload: Any,
    *,
    media_type: str = "application/json",
) -> FileArtifact:
    path = safe_artifact_path(output_root, relative_path)
    if hasattr(payload, "to_dict"):
        payload = payload.to_dict()
    atomic_write_json(path, payload)
    return file_artifact(output_root, path, media_type=media_type)


def file_artifact(
    output_root: Path,
    path: Path,
    *,
    media_type: str,
) -> FileArtifact:
    return FileArtifact(
        path=_relative(output_root, path),
        sha256=sha256_file(path),
        media_type=media_type,
        byte_count=path.stat().st_size,
    )
