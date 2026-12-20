"""Bounded deterministic sampling for ASCII and binary PLY point clouds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

from cog4d.io.mesh import binary_vertex_dtype, read_ply_header


@dataclass(frozen=True, slots=True)
class SampledPointCloud:
    """A bounded sample plus the authenticated PLY header vertex count."""

    points: NDArray[np.float32]
    colors: NDArray[np.uint8] | None
    declared_point_count: int


@dataclass(frozen=True, slots=True)
class PointSegment:
    """One contiguous authored PLY segment and its retained-point budget."""

    point_count: int
    max_points: int

    def __post_init__(self) -> None:
        if self.point_count < 0 or self.max_points < 0:
            raise ValueError("segment count and limit must be non-negative")


def deterministic_sample_indices(count: int, limit: int) -> NDArray[np.int64]:
    """Choose stable, approximately uniform row indices without random state."""

    if count < 0 or limit < 0:
        raise ValueError("sample count and limit must be non-negative")
    if count == 0 or limit == 0:
        return np.empty((0,), dtype=np.int64)
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.unique(np.linspace(0, count - 1, limit, dtype=np.int64))


def _ascii_vertex_header(
    handle: TextIO,
    path: Path,
) -> tuple[int, tuple[str, ...]]:
    if handle.readline().strip() != "ply":
        raise ValueError(f"not a PLY file: {path}")
    vertex_count: int | None = None
    vertex_properties: list[str] = []
    in_vertex_element = False
    ascii_format = False
    while True:
        line = handle.readline()
        if not line:
            raise ValueError(f"PLY header has no end_header: {path}")
        stripped = line.strip()
        if stripped == "format ascii 1.0":
            ascii_format = True
            continue
        if stripped.startswith("format "):
            raise ValueError(f"only ASCII PLY is supported: {path}")
        if stripped.startswith("element vertex "):
            vertex_count = int(stripped.rsplit(" ", 1)[1])
            in_vertex_element = True
            continue
        if stripped.startswith("element "):
            in_vertex_element = False
            continue
        if in_vertex_element and stripped.startswith("property "):
            vertex_properties.append(stripped.rsplit(" ", 1)[1])
            continue
        if stripped == "end_header":
            break
    if not ascii_format:
        raise ValueError(f"PLY header has no ASCII format declaration: {path}")
    if vertex_count is None or vertex_count < 0:
        raise ValueError(f"PLY header has an invalid vertex count: {path}")
    for name in ("x", "y", "z"):
        if name not in vertex_properties:
            raise ValueError(f"PLY vertex table has no {name} property: {path}")
    return vertex_count, tuple(vertex_properties)


def _selected_indices(
    declared_count: int,
    max_points: int,
    segments: tuple[PointSegment, ...] | None,
) -> NDArray[np.int64]:
    if segments is None:
        return deterministic_sample_indices(declared_count, max_points)
    if sum(item.point_count for item in segments) != declared_count:
        raise ValueError("PLY segment counts disagree with the declared point count")
    if sum(item.max_points for item in segments) > max_points:
        raise ValueError("PLY segment budgets exceed max_points")
    offset = 0
    selected_parts: list[NDArray[np.int64]] = []
    for segment in segments:
        local = deterministic_sample_indices(segment.point_count, segment.max_points)
        selected_parts.append(local + offset)
        offset += segment.point_count
    return (
        np.concatenate(selected_parts)
        if selected_parts
        else np.empty((0,), dtype=np.int64)
    )


def _sample_binary(
    path: Path,
    *,
    expected_point_count: int,
    max_points: int,
    segments: tuple[PointSegment, ...] | None,
) -> SampledPointCloud:
    header = read_ply_header(path)
    if header.vertex_count != expected_point_count:
        raise ValueError(
            "PLY header point count disagrees with artifact declaration: "
            f"{header.vertex_count} != {expected_point_count}"
        )
    dtype = binary_vertex_dtype(header, path)
    payload_end = header.data_offset + header.vertex_count * dtype.itemsize
    if path.stat().st_size < payload_end:
        raise ValueError(f"truncated PLY vertex table: {path}")
    selected = _selected_indices(header.vertex_count, max_points, segments)
    mapped = np.memmap(
        path,
        mode="r",
        dtype=dtype,
        offset=header.data_offset,
        shape=(header.vertex_count,),
    )
    try:
        records = np.asarray(mapped[selected])
        points = np.column_stack((records["x"], records["y"], records["z"]))
        colors = np.column_stack(
            (records["red"], records["green"], records["blue"])
        )
    finally:
        del mapped
    points = np.asarray(points, dtype=np.float32)
    if not np.isfinite(points).all():
        raise ValueError(f"sampled PLY vertex is non-finite: {path}")
    return SampledPointCloud(
        points=points,
        colors=np.asarray(colors, dtype=np.uint8),
        declared_point_count=header.vertex_count,
    )


def sample_ascii_point_cloud(
    path: Path,
    *,
    expected_point_count: int,
    max_points: int,
    segments: tuple[PointSegment, ...] | None = None,
) -> SampledPointCloud:
    """Sample legacy ASCII or COG4D binary PLY deterministically."""

    if expected_point_count < 0:
        raise ValueError("expected_point_count must be non-negative")
    if read_ply_header(path).is_binary:
        return _sample_binary(
            path,
            expected_point_count=expected_point_count,
            max_points=max_points,
            segments=segments,
        )
    with path.open("r", encoding="ascii", newline="") as handle:
        declared_count, properties = _ascii_vertex_header(handle, path)
        if declared_count != expected_point_count:
            raise ValueError(
                "PLY header point count disagrees with artifact declaration: "
                f"{declared_count} != {expected_point_count}"
            )
        xyz_indices = tuple(properties.index(name) for name in ("x", "y", "z"))
        has_rgb = all(name in properties for name in ("red", "green", "blue"))
        rgb_indices = (
            tuple(properties.index(name) for name in ("red", "green", "blue"))
            if has_rgb
            else None
        )
        selected = _selected_indices(declared_count, max_points, segments)
        points = np.empty((len(selected), 3), dtype=np.float32)
        colors = (
            np.empty((len(selected), 3), dtype=np.uint8)
            if rgb_indices is not None
            else None
        )
        selection_cursor = 0
        for row_index in range(declared_count):
            line = handle.readline()
            if not line:
                raise ValueError(f"truncated PLY vertex table: {path}")
            if (
                selection_cursor >= len(selected)
                or row_index != selected[selection_cursor]
            ):
                continue
            values = line.strip().split()
            if len(values) < len(properties):
                raise ValueError(f"truncated sampled PLY vertex row: {path}")
            point = np.asarray(
                [float(values[index]) for index in xyz_indices],
                dtype=np.float32,
            )
            if not np.isfinite(point).all():
                raise ValueError(f"sampled PLY vertex is non-finite: {path}")
            points[selection_cursor] = point
            if colors is not None and rgb_indices is not None:
                color = np.asarray(
                    [int(values[index]) for index in rgb_indices],
                    dtype=np.int64,
                )
                if np.any((color < 0) | (color > 255)):
                    raise ValueError(f"sampled PLY color is outside [0,255]: {path}")
                colors[selection_cursor] = color.astype(np.uint8)
            selection_cursor += 1
        if selection_cursor != len(selected):
            raise ValueError(f"could not collect deterministic PLY sample: {path}")
    return SampledPointCloud(
        points=points,
        colors=colors,
        declared_point_count=declared_count,
    )
