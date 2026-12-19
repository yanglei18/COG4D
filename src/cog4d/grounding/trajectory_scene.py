"""Input-only rigid trajectory refinement for a single scene."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.grounding.models import PoseState
from cog4d.grounding.rigid_scene import RigidTrack, RigidUpdate, refine_rigid_scene
from cog4d.grounding.scale_postfit import (
    ScaleCenterFit,
    apply_scale_center,
    fit_scale_center,
)
from cog4d.grounding.silhouette_center import smooth_pose_centers
from cog4d.grounding.sphere_refinement import SphereFrame
from cog4d.grounding.trajectory_refinement import Proposal, refine_trajectory
from cog4d.grounding.visible_track import VisibleFrame

Points = NDArray[np.float64]


def contour_rays(
    uv: Points, inverse_intrinsics: Points, *, width: int, height: int
) -> Points:
    """Convert pixel centers to camera rays using normalized row-vector intrinsics."""
    uv = np.asarray(uv, dtype=float)
    matrix = np.asarray(inverse_intrinsics, dtype=float)
    if (
        width <= 0
        or height <= 0
        or uv.ndim != 2
        or uv.shape[1] != 2
        or not np.isfinite(uv).all()
    ):
        raise ValueError("expected finite contour pixels and positive image dimensions")
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[:, 2], [0, 0, 1])
        or np.linalg.matrix_rank(matrix) < 3
    ):
        raise ValueError("expected a nonsingular inverse projection with unit Z")
    pixels = np.column_stack(((uv + 0.5) / [width, height], np.ones(len(uv))))
    return np.asarray(pixels @ matrix, dtype=float)


def mask_contour_rays(mask: NDArray[np.bool_], inverse_intrinsics: Points) -> Points:
    """Return external silhouette rays, dropping small masks and isolated specks."""
    from importlib import import_module

    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("expected a boolean image mask")
    area = np.count_nonzero(mask)
    if area < 512:
        return np.empty((0, 3))
    cv2 = import_module("cv2")
    contours = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    pixels = [c[:, 0] for c in contours if cv2.contourArea(c) > max(0.002 * area, 28)]
    if not pixels:
        return np.empty((0, 3))
    h, w = mask.shape
    return contour_rays(np.vstack(pixels), inverse_intrinsics, width=w, height=h)


@dataclass(frozen=True, slots=True)
class TrajectoryInput:
    """One rigid track with supported observations in a common target scene."""

    vertices: Points
    faces: NDArray[np.int64]
    shared_scale: float
    poses: Mapping[int, PoseState]
    frames: Mapping[int, VisibleFrame]
    source_cameras: Mapping[int, Points]
    source_scales: Mapping[int, float]
    depth_factor: float
    rays: Mapping[int, Points] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrajectorySolution:
    """Path decisions, scale diagnostics and rigid poses before center smoothing."""

    path: dict[int, Proposal]
    fit: ScaleCenterFit
    rigid: RigidUpdate
    center_samples: Points

    def smooth(self, *, shape_changed: bool = False) -> dict[int, PoseState]:
        """Keep the original anchor for smoothing even when exporting a refined shape.

        Set shape_changed only for an accepted post-solve mesh correction.
        The output keeps every fitted rotation and all gaps in pose support.
        """
        return smooth_pose_centers(
            self.center_samples,
            self.rigid.shared_scale,
            self.rigid.poses,
            motion_weight=16.0 if shape_changed else 4.0,
        )


def refine_scene_trajectories(
    sequence_id: str, inputs: Mapping[str, TrajectoryInput], *, seed: int = 0
) -> dict[str, TrajectorySolution]:
    """Refine paths first, then scales and supported contacts across the scene.

    Keys are track identities from the hypotheses. Return only tracks with
    poses. The track key seeds area sampling but never selects a solver.
    Provide the mesh that generated each track's correspondences.
    """
    cameras: dict[int, Points] = {}
    tracks: dict[str, RigidTrack] = {}
    support: dict[str, dict[int, SphereFrame]] = {}
    solutions: dict[str, TrajectorySolution] = {}
    for uid, data in inputs.items():
        if not data.rays.keys() <= data.poses.keys():
            raise ValueError("contours require supported poses")
        if not data.poses:
            if data.frames or data.source_cameras or data.source_scales:
                raise ValueError("empty track has inconsistent support")
            continue
        key = stable_seed(seed, uid)
        v, f = data.vertices, data.faces
        scale = data.shared_scale
        path = refine_trajectory(
            sample_mesh_surface(v, f, 8192, key),
            scale,
            data.poses,
            data.frames,
            data.source_cameras,
            data.source_scales,
            data.depth_factor,
            sequence_id=sequence_id,
            track_uid=uid,
        )
        poses = {i: p.pose for i, p in path.items()}
        observations = []
        support[uid] = {}
        for i, p in poses.items():
            frame = data.frames[i]
            camera = np.asarray(frame.world_from_camera, dtype=float)
            if not np.allclose(
                cameras.setdefault(i, camera), camera, atol=1e-6, rtol=0
            ):
                raise ValueError("inconsistent target cameras for the same frame")
            xyz = np.asarray(frame.camera_points, dtype=float) * data.depth_factor
            xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)]
            a = camera[:3, :3]
            observations.append(
                (i, xyz, a.T @ p.rotation, (p.translation - camera[:3, 3]) @ a)
            )
            if i in data.rays:
                support[uid][i] = SphereFrame(xyz, camera, data.rays[i])
        fit = fit_scale_center(
            sample_mesh_surface(v, f, 32768, key) * scale, observations
        )
        scale, states = apply_scale_center(scale, poses, fit)
        tracks[uid] = RigidTrack(sample_mesh_surface(v, f, 65536, key), scale, states)
        solutions[uid] = TrajectorySolution(
            path, fit, RigidUpdate(scale, states), sample_mesh_surface(v, f, 4096, key)
        )

    updates = refine_rigid_scene(tracks, support, cameras)
    for uid, update in updates.items():
        prior = solutions[uid]
        solutions[uid] = TrajectorySolution(
            prior.path, prior.fit, update, prior.center_samples
        )
    return solutions
