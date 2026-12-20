"""Deterministic NumPy payload generators used by mock backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
UInt8Array = NDArray[np.uint8]
ScalarT = TypeVar("ScalarT", bound=np.generic)


@dataclass(frozen=True)
class MockGeometryArrays:
    """In-memory arrays for one deterministic mock geometry frame."""

    pointmap: FloatArray
    confidence: FloatArray
    raw_confidence: FloatArray
    validity: BoolArray
    c2w: FloatArray
    world_points: FloatArray


@dataclass(frozen=True)
class MockTrackArrays:
    """Mask, realized bounding box, and score for one mock observation."""

    mask: BoolArray
    bbox_xyxy: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True)
class MockMeshArrays:
    """Nondegenerate colored triangle mesh arrays."""

    vertices: FloatArray
    faces: IntArray
    colors: UInt8Array


def make_geometry_arrays(
    frame_index: int,
    height: int,
    width: int,
    translation_step: float = 0.05,
) -> MockGeometryArrays:
    """Create an analytic pointmap and its exactly transformed world points."""

    _validate_image_shape(height, width)
    y_coordinates, x_coordinates = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    depth = (
        np.float32(1.0 + 0.025 * frame_index)
        + np.float32(0.08) * np.square(x_coordinates)
        + np.float32(0.04) * np.square(y_coordinates)
    )
    pointmap = np.stack((x_coordinates, y_coordinates, depth), axis=-1).astype(
        np.float32,
        copy=False,
    )

    radial_distance = np.sqrt(np.square(x_coordinates) + np.square(y_coordinates))
    raw_confidence = (np.float32(3.0) - radial_distance).astype(np.float32)
    confidence = (np.float32(1.0) / (np.float32(1.0) + np.exp(-raw_confidence))).astype(
        np.float32
    )
    validity = np.ones((height, width), dtype=np.bool_)

    c2w = np.eye(4, dtype=np.float32)
    c2w[0, 3] = np.float32(frame_index * translation_step)
    c2w[1, 3] = np.float32(frame_index * translation_step * 0.5)
    world_points = (pointmap @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)

    return MockGeometryArrays(
        pointmap=_readonly(pointmap),
        confidence=_readonly(confidence),
        raw_confidence=_readonly(raw_confidence),
        validity=_readonly(validity),
        c2w=_readonly(c2w),
        world_points=_readonly(world_points),
    )


def make_bbox_track_arrays(
    bbox_xyxy: tuple[float, float, float, float],
    height: int,
    width: int,
    *,
    frame_offset: int = 0,
    motion_pixels_per_frame: int = 1,
    normalized: bool = False,
) -> MockTrackArrays:
    """Rasterize a bbox after a deterministic horizontal frame displacement."""

    _validate_image_shape(height, width)
    x_min, y_min, x_max, y_max = bbox_xyxy
    if normalized:
        x_min, x_max = x_min * width, x_max * width
        y_min, y_max = y_min * height, y_max * height

    displacement = frame_offset * motion_pixels_per_frame
    x_min += displacement
    x_max += displacement
    x_start = max(0, min(width, int(np.floor(x_min))))
    x_stop = max(0, min(width, int(np.ceil(x_max))))
    y_start = max(0, min(height, int(np.floor(y_min))))
    y_stop = max(0, min(height, int(np.ceil(y_max))))
    if x_stop <= x_start or y_stop <= y_start:
        raise ValueError(
            "Mock bbox does not overlap the frame after clipping: "
            f"{bbox_xyxy!r} for shape {(height, width)!r}."
        )

    mask = np.zeros((height, width), dtype=np.bool_)
    mask[y_start:y_stop, x_start:x_stop] = True
    score = max(0.5, 0.99 - 0.01 * abs(frame_offset))
    return MockTrackArrays(
        mask=_readonly(mask),
        bbox_xyxy=(float(x_start), float(y_start), float(x_stop), float(y_stop)),
        score=float(score),
    )


def make_colored_uv_sphere(
    *,
    latitude_segments: int = 12,
    longitude_segments: int = 16,
    radius: float = 0.5,
) -> MockMeshArrays:
    """Create a deterministic UV sphere with more than 100 vertices/faces."""

    vertex_count = 2 + (latitude_segments - 1) * longitude_segments
    face_count = 2 * longitude_segments * (latitude_segments - 1)
    if (
        latitude_segments < 3
        or longitude_segments < 3
        or vertex_count <= 100
        or face_count <= 100
    ):
        raise ValueError(
            "Mock mesh segmentation must produce more than 100 vertices and faces."
        )
    if radius <= 0.0:
        raise ValueError("Mock mesh radius must be positive.")

    vertices: list[tuple[float, float, float]] = [(0.0, radius, 0.0)]
    for latitude in range(1, latitude_segments):
        theta = np.pi * latitude / latitude_segments
        for longitude in range(longitude_segments):
            phi = 2.0 * np.pi * longitude / longitude_segments
            vertices.append(
                (
                    radius * float(np.sin(theta) * np.cos(phi)),
                    radius * float(np.cos(theta)),
                    radius * float(np.sin(theta) * np.sin(phi)),
                )
            )
    vertices.append((0.0, -radius, 0.0))
    vertex_array = np.asarray(vertices, dtype=np.float32)

    faces: list[tuple[int, int, int]] = []
    top_vertex = 0
    bottom_vertex = len(vertices) - 1
    first_ring = 1
    for longitude in range(longitude_segments):
        next_longitude = (longitude + 1) % longitude_segments
        faces.append((top_vertex, first_ring + next_longitude, first_ring + longitude))

    for latitude in range(latitude_segments - 2):
        current_ring = 1 + latitude * longitude_segments
        next_ring = current_ring + longitude_segments
        for longitude in range(longitude_segments):
            next_longitude = (longitude + 1) % longitude_segments
            current = current_ring + longitude
            current_next = current_ring + next_longitude
            lower = next_ring + longitude
            lower_next = next_ring + next_longitude
            faces.append((current, current_next, lower))
            faces.append((current_next, lower_next, lower))

    last_ring = bottom_vertex - longitude_segments
    for longitude in range(longitude_segments):
        next_longitude = (longitude + 1) % longitude_segments
        faces.append((last_ring + longitude, last_ring + next_longitude, bottom_vertex))
    face_array = np.asarray(faces, dtype=np.int64)

    normalized_colors = np.clip(
        (vertex_array / np.float32(radius) + np.float32(1.0)) * np.float32(127.5),
        0.0,
        255.0,
    )
    color_array = np.rint(normalized_colors).astype(np.uint8)
    return MockMeshArrays(
        vertices=_readonly(vertex_array),
        faces=_readonly(face_array),
        colors=_readonly(color_array),
    )


def _validate_image_shape(height: int, width: int) -> None:
    if height <= 0 or width <= 0:
        raise ValueError(
            f"Image dimensions must be positive, received {(height, width)!r}."
        )


def _readonly(array: NDArray[ScalarT]) -> NDArray[ScalarT]:
    array.setflags(write=False)
    return array
