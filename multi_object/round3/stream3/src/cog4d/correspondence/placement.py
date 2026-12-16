"""Coordinate-safe initialization from SAM3D completion metadata."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import CompletionTransform, CoordinateMetadata
from cog4d.correspondence.models import CoarsePlacement, PoseSeed

_P3D_TO_OPENCV = np.diag((-1.0, -1.0, 1.0)).astype(np.float64)
_GLB_TO_Z_UP = np.asarray(
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    dtype=np.float64,
)
_SUPPORTED_SAM3D_CONVERSIONS = {
    "sam3d_glb_y_up_v1": _GLB_TO_Z_UP,
    "sam3d_raw_z_up_v1": np.eye(3, dtype=np.float64),
}


def completion_cue_to_scene_placement(
    *,
    transform: CompletionTransform | None,
    canonical_coordinate: CoordinateMetadata,
    reference_c2w: NDArray[np.floating],
) -> CoarsePlacement | None:
    """Map a SAM3D canonical-to-camera cue into Pi3X scene coordinates.

    SAM3D applies its pose using row vectors in PyTorch3D camera coordinates,
    while COG4D stores column-style rotations in ``CoarsePlacement``.  This
    helper makes the GLB-to-z-up, PyTorch3D-to-OpenCV, and camera-to-world
    conversions explicit.  Non-SAM3D canonical spaces return ``None`` so that
    synthetic and third-party completion backends retain the geometric
    initialization path.
    """

    if canonical_coordinate.space != "sam3d_canonical_object":
        return None
    if transform is None:
        raise ValueError("SAM3D completion is missing its placement transform")
    stored_to_pose = _SUPPORTED_SAM3D_CONVERSIONS.get(
        canonical_coordinate.conversion_version
    )
    if stored_to_pose is None:
        raise ValueError(
            "unsupported SAM3D canonical conversion: "
            f"{canonical_coordinate.conversion_version}"
        )
    scale_values = np.asarray(transform.scale, dtype=np.float64)
    if not np.allclose(scale_values, scale_values[0], atol=1e-6, rtol=1e-6):
        raise ValueError(
            "SAM3D coarse placement requires an isotropic completion scale"
        )
    pose = sam3d_pose_to_scene_seed(
        rotation_camera=transform.rotation,
        translation_camera=transform.translation,
        canonical_coordinate=canonical_coordinate,
        observation_c2w=reference_c2w,
    )
    return CoarsePlacement(
        scale=float(scale_values[0]),
        rotation=pose.rotation,
        translation=pose.translation,
    )


def sam3d_pose_to_scene_seed(
    *,
    rotation_camera: object,
    translation_camera: object,
    canonical_coordinate: CoordinateMetadata,
    observation_c2w: NDArray[np.floating],
) -> PoseSeed:
    """Convert a scale-free SAM3D camera pose into the Pi3X scene frame."""

    if canonical_coordinate.space != "sam3d_canonical_object":
        raise ValueError("pose conversion requires a SAM3D canonical object")
    stored_to_pose = _SUPPORTED_SAM3D_CONVERSIONS.get(
        canonical_coordinate.conversion_version
    )
    if stored_to_pose is None:
        raise ValueError(
            "unsupported SAM3D canonical conversion: "
            f"{canonical_coordinate.conversion_version}"
        )
    camera_to_world = np.asarray(observation_c2w, dtype=np.float64)
    if camera_to_world.shape != (4, 4) or not np.isfinite(camera_to_world).all():
        raise ValueError("observation_c2w must be a finite 4x4 matrix")
    if not np.allclose(camera_to_world[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6, rtol=0.0):
        raise ValueError("observation_c2w must have a rigid homogeneous last row")

    camera_rotation = camera_to_world[:3, :3]
    sam3d_rotation = np.asarray(rotation_camera, dtype=np.float64)
    if sam3d_rotation.shape != (3, 3) or not np.isfinite(sam3d_rotation).all():
        raise ValueError("rotation_camera must be a finite 3x3 matrix")
    rotation = camera_rotation @ _P3D_TO_OPENCV @ sam3d_rotation.T @ stored_to_pose.T
    translation_p3d = np.asarray(translation_camera, dtype=np.float64).reshape(-1)
    if translation_p3d.shape != (3,) or not np.isfinite(translation_p3d).all():
        raise ValueError("translation_camera must be a finite 3-vector")
    translation = (
        camera_rotation @ _P3D_TO_OPENCV @ translation_p3d + camera_to_world[:3, 3]
    )
    return PoseSeed(
        rotation=rotation,
        translation=translation,
    )


def render_scale_from_extents(
    *,
    canonical_points: NDArray[np.floating],
    foreground_points: NDArray[np.floating],
) -> float:
    """Estimate a temporary render scale from canonical and foreground extents."""

    canonical = _finite_partial(canonical_points, "canonical_points")
    foreground = _finite_partial(foreground_points, "foreground_points")
    canonical_extent = float(np.linalg.norm(np.ptp(canonical, axis=0)))
    foreground_extent = float(np.linalg.norm(np.ptp(foreground, axis=0)))
    if canonical_extent <= 1e-9 or foreground_extent <= 1e-9:
        raise ValueError("render scale requires non-degenerate geometry extents")
    return foreground_extent / canonical_extent


def translate_placement_between_partials(
    placement: CoarsePlacement,
    *,
    reference_partial: NDArray[np.floating],
    current_partial: NDArray[np.floating],
) -> CoarsePlacement:
    """Transport a reference cue using the observed object-center displacement."""

    reference = _finite_partial(reference_partial, "reference_partial")
    current = _finite_partial(current_partial, "current_partial")
    displacement = np.median(current, axis=0) - np.median(reference, axis=0)
    return CoarsePlacement(
        scale=placement.scale,
        rotation=placement.rotation,
        translation=placement.translation + displacement,
    )


def _finite_partial(value: NDArray[np.floating], name: str) -> NDArray[np.float64]:
    points = np.asarray(value, dtype=np.float64).reshape(-1, 3)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError(f"{name} requires at least three finite 3D points")
    return points


__all__ = [
    "completion_cue_to_scene_placement",
    "render_scale_from_extents",
    "sam3d_pose_to_scene_seed",
    "translate_placement_between_partials",
]
