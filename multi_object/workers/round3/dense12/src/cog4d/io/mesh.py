"""Dependency-light, atomic PLY I/O for COG4D geometry artifacts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

_VERTEX_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
)
_FACE_DTYPE = np.dtype(
    [("count", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")]
)
_VERTEX_PROPERTIES = (
    ("float", "x"),
    ("float", "y"),
    ("float", "z"),
    ("uchar", "red"),
    ("uchar", "green"),
    ("uchar", "blue"),
)
_WRITE_CHUNK_SIZE = 1_048_576


@dataclass(frozen=True, slots=True)
class PlyHeader:
    """Minimal PLY header metadata required by COG4D readers."""

    encoding: str
    vertex_count: int
    face_count: int
    vertex_properties: tuple[tuple[str, str], ...]
    data_offset: int

    @property
    def is_binary(self) -> bool:
        return self.encoding == "binary_little_endian"


def _validate_points(points: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    value = np.asarray(points, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError(f"Expected points with shape [N,3], got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("PLY points must be finite")
    return value


def _validate_colors(colors: NDArray[np.generic], count: int) -> NDArray[np.uint8]:
    value = np.asarray(colors)
    if value.shape != (count, 3):
        raise ValueError(f"Expected colors with shape [{count},3], got {value.shape}")
    if np.issubdtype(value.dtype, np.floating):
        value = np.clip(value, 0.0, 1.0) * 255.0
    return np.asarray(np.clip(value, 0, 255), dtype=np.uint8)


def _colors_or_default(
    colors: NDArray[np.generic] | None,
    count: int,
) -> NDArray[np.uint8]:
    if colors is None:
        return np.full((count, 3), 180, dtype=np.uint8)
    return _validate_colors(colors, count)


def _header(vertex_count: int, face_count: int = 0) -> bytes:
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {vertex_count}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if face_count:
        lines.extend(
            (
                f"element face {face_count}",
                "property list uchar int vertex_indices",
            )
        )
    lines.append("end_header")
    return ("\n".join(lines) + "\n").encode("ascii")


def _write_vertices(
    handle: BinaryIO,
    vertices: NDArray[np.float32],
    colors: NDArray[np.uint8],
) -> None:
    for start in range(0, len(vertices), _WRITE_CHUNK_SIZE):
        stop = min(start + _WRITE_CHUNK_SIZE, len(vertices))
        records = np.empty(stop - start, dtype=_VERTEX_DTYPE)
        records["x"] = vertices[start:stop, 0]
        records["y"] = vertices[start:stop, 1]
        records["z"] = vertices[start:stop, 2]
        records["red"] = colors[start:stop, 0]
        records["green"] = colors[start:stop, 1]
        records["blue"] = colors[start:stop, 2]
        handle.write(records.tobytes(order="C"))


def _write_faces(handle: BinaryIO, faces: NDArray[np.int64]) -> None:
    for start in range(0, len(faces), _WRITE_CHUNK_SIZE):
        stop = min(start + _WRITE_CHUNK_SIZE, len(faces))
        records = np.empty(stop - start, dtype=_FACE_DTYPE)
        records["count"] = 3
        records["a"] = faces[start:stop, 0]
        records["b"] = faces[start:stop, 1]
        records["c"] = faces[start:stop, 2]
        handle.write(records.tobytes(order="C"))


def _atomic_binary_write(
    path: Path,
    *,
    header: bytes,
    vertices: NDArray[np.float32],
    colors: NDArray[np.uint8],
    faces: NDArray[np.int64] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(header)
        _write_vertices(handle, vertices, colors)
        if faces is not None:
            _write_faces(handle, faces)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_point_cloud_ply(
    path: Path,
    points: NDArray[np.floating[Any]],
    colors: NDArray[np.generic] | None = None,
) -> None:
    """Write a finite colored point cloud as atomic binary little-endian PLY."""

    vertices = _validate_points(points)
    rgb = _colors_or_default(colors, len(vertices))
    _atomic_binary_write(
        path,
        header=_header(len(vertices)),
        vertices=vertices,
        colors=rgb,
    )


def write_mesh_ply(
    path: Path,
    vertices: NDArray[np.floating[Any]],
    faces: NDArray[np.integer[Any]],
    colors: NDArray[np.generic] | None = None,
) -> None:
    """Write a colored triangular mesh as atomic binary little-endian PLY."""

    vertex_array = _validate_points(vertices)
    face_array = np.asarray(faces, dtype=np.int64)
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise ValueError(f"Expected triangular faces [F,3], got {face_array.shape}")
    if face_array.size and (
        face_array.min() < 0 or face_array.max() >= len(vertex_array)
    ):
        raise ValueError("Mesh face index is outside the vertex array")
    if face_array.size and face_array.max() > np.iinfo(np.int32).max:
        raise ValueError("Mesh face index exceeds binary PLY int32 range")
    rgb = _colors_or_default(colors, len(vertex_array))
    _atomic_binary_write(
        path,
        header=_header(len(vertex_array), len(face_array)),
        vertices=vertex_array,
        colors=rgb,
        faces=face_array,
    )


def read_ply_header(path: Path) -> PlyHeader:
    """Read an ASCII or little-endian binary PLY header without touching payload."""

    encoding: str | None = None
    vertex_count = 0
    face_count = 0
    properties: list[tuple[str, str]] = []
    current_element: str | None = None
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        while True:
            raw = handle.readline()
            if not raw:
                raise ValueError(f"PLY header has no end_header: {path}")
            line = raw.decode("ascii", errors="strict").strip()
            if line.startswith("format "):
                parts = line.split()
                if len(parts) != 3 or parts[2] != "1.0":
                    raise ValueError(f"unsupported PLY format declaration: {path}")
                encoding = parts[1]
            elif line.startswith("element vertex "):
                vertex_count = int(line.rsplit(" ", 1)[1])
                current_element = "vertex"
            elif line.startswith("element face "):
                face_count = int(line.rsplit(" ", 1)[1])
                current_element = "face"
            elif line.startswith("element "):
                current_element = None
            elif line.startswith("property ") and current_element == "vertex":
                parts = line.split()
                if len(parts) != 3:
                    raise ValueError(f"unsupported PLY vertex property: {path}")
                properties.append((parts[1], parts[2]))
            elif line == "end_header":
                offset = handle.tell()
                break
    if encoding not in {"ascii", "binary_little_endian"}:
        raise ValueError(f"unsupported PLY encoding {encoding!r}: {path}")
    if vertex_count < 0 or face_count < 0:
        raise ValueError(f"PLY element count must be non-negative: {path}")
    return PlyHeader(
        encoding=encoding,
        vertex_count=vertex_count,
        face_count=face_count,
        vertex_properties=tuple(properties),
        data_offset=offset,
    )


def read_ply_counts(path: Path) -> tuple[int, int]:
    """Read declared vertex and face counts from an ASCII/binary PLY header."""

    header = read_ply_header(path)
    return header.vertex_count, header.face_count


def binary_vertex_dtype(header: PlyHeader, path: Path) -> np.dtype[Any]:
    """Return the fixed COG4D binary vertex dtype after strict validation."""

    if not header.is_binary or header.vertex_properties != _VERTEX_PROPERTIES:
        raise ValueError(f"unsupported binary PLY vertex layout: {path}")
    return _VERTEX_DTYPE


def _binary_vertices(
    path: Path,
    header: PlyHeader,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    dtype = binary_vertex_dtype(header, path)
    with path.open("rb") as handle:
        handle.seek(header.data_offset)
        records = np.fromfile(handle, dtype=dtype, count=header.vertex_count)
    if len(records) != header.vertex_count:
        raise ValueError(f"truncated PLY vertex table: {path}")
    points = np.column_stack((records["x"], records["y"], records["z"]))
    colors = np.column_stack((records["red"], records["green"], records["blue"]))
    return np.asarray(points, dtype=np.float32), np.asarray(colors, dtype=np.uint8)


def _ascii_vertices(
    path: Path,
    header: PlyHeader,
) -> tuple[NDArray[np.float32], NDArray[np.uint8] | None, BinaryIO]:
    names = tuple(name for _, name in header.vertex_properties)
    xyz = tuple(names.index(name) for name in ("x", "y", "z"))
    rgb = (
        tuple(names.index(name) for name in ("red", "green", "blue"))
        if all(name in names for name in ("red", "green", "blue"))
        else None
    )
    handle = path.open("rb")
    handle.seek(header.data_offset)
    points = np.empty((header.vertex_count, 3), dtype=np.float32)
    colors = (
        np.empty((header.vertex_count, 3), dtype=np.uint8) if rgb is not None else None
    )
    for index in range(header.vertex_count):
        raw = handle.readline()
        values = raw.decode("ascii", errors="strict").strip().split() if raw else []
        if len(values) < len(names):
            handle.close()
            raise ValueError(f"truncated PLY vertex table: {path}")
        points[index] = [float(values[item]) for item in xyz]
        if colors is not None and rgb is not None:
            colors[index] = [int(values[item]) for item in rgb]
    return points, colors, handle


def read_ascii_ply_vertices(
    path: Path,
) -> tuple[NDArray[np.float32], NDArray[np.uint8] | None]:
    """Read vertices from legacy ASCII or COG4D binary PLY."""

    header = read_ply_header(path)
    if header.is_binary:
        return _binary_vertices(path, header)
    points, colors, handle = _ascii_vertices(path, header)
    handle.close()
    return points, colors


def read_ascii_mesh_ply(
    path: Path,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.uint8] | None]:
    """Read a triangular mesh from legacy ASCII or COG4D binary PLY."""

    header = read_ply_header(path)
    if header.is_binary:
        points, colors = _binary_vertices(path, header)
        face_offset = header.data_offset + header.vertex_count * _VERTEX_DTYPE.itemsize
        with path.open("rb") as handle:
            handle.seek(face_offset)
            records = np.fromfile(handle, dtype=_FACE_DTYPE, count=header.face_count)
        if len(records) != header.face_count:
            raise ValueError(f"truncated PLY face table: {path}")
        if np.any(records["count"] != 3):
            raise ValueError(f"COG4D mesh requires triangular faces: {path}")
        faces = np.column_stack((records["a"], records["b"], records["c"]))
        return points, np.asarray(faces, dtype=np.int64), colors
    ascii_points, ascii_colors, ascii_handle = _ascii_vertices(path, header)
    faces = np.empty((header.face_count, 3), dtype=np.int64)
    try:
        for index in range(header.face_count):
            raw = ascii_handle.readline()
            values = raw.decode("ascii", errors="strict").strip().split() if raw else []
            if len(values) != 4 or values[0] != "3":
                raise ValueError(f"COG4D mesh requires triangular faces: {path}")
            faces[index] = [int(value) for value in values[1:]]
    finally:
        ascii_handle.close()
    return ascii_points, faces, ascii_colors
