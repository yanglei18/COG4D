"""Opt-in geometric refinement of already grounded tracks in one RGB video."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.contact_refinement import (
    fit_sphere,
    fit_vessel,
    refine_vessel_depth,
)
from cog4d.grounding.models import PoseState
from cog4d.grounding.sphere_refinement import SphereFrame, refine_sphere_track

Points = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RigidTrack:
    """Unscaled canonical surface samples and existing scene poses by frame."""

    surface: Points
    shared_scale: float
    poses: Mapping[int, PoseState]


@dataclass(frozen=True, slots=True)
class RigidUpdate:
    """Replacement scale and poses, with the frames supporting each correction."""

    shared_scale: float
    poses: dict[int, PoseState]
    tangent_frames: tuple[int, ...] = ()
    contact_frames: tuple[int, ...] = ()


def refine_rigid_scene(
    tracks: Mapping[str, RigidTrack],
    observations: Mapping[str, Mapping[int, SphereFrame]],
    world_from_camera: Mapping[int, Points],
) -> dict[str, RigidUpdate]:
    """Use silhouette tangents first, then test a unique sphere and vessel pair.

    Call separately per sequence after the shared-scale solve. Supply at least
    4096 area samples per supported track. Camera points must have the same units
    as the scene. Contour rays, pointmaps and cameras come from the input stream.
    Omit observations without contour evidence. A supported radius correction
    changes the scale for the whole track, keeping unsupported world centers fixed.

    Only tracks with updates are returned. Each retains its original frame keys
    and rotations. Multiple plausible contact partners suppress contact transfer.
    """
    if not observations.keys() <= tracks.keys():
        raise ValueError("unexpected observations for an unknown track")

    spheres: list[str] = []
    vessels: list[str] = []
    updates: dict[str, RigidUpdate] = {}
    for uid, track in tracks.items():
        scale = track.shared_scale
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("expected a positive finite shared scale")
        frames = observations.get(uid, {})
        if not frames.keys() <= track.poses.keys():
            raise ValueError("observations must have existing poses")
        if not track.poses:
            continue

        surface = np.asarray(track.surface, dtype=float)
        if fit_sphere(surface * scale) is None:
            if fit_vessel(surface * scale) is not None:
                vessels.append(uid)
            continue

        spheres.append(uid)
        if len(frames) < max(20, 0.6 * len(track.poses)):
            continue
        for i, frame in frames.items():
            if i in world_from_camera and not np.allclose(
                frame.world_from_camera, world_from_camera[i], rtol=0, atol=1e-6
            ):
                raise ValueError("inconsistent input cameras for the same frame")
        fit = refine_sphere_track(surface, scale, track.poses, frames, adaptive=True)
        if fit.poses:
            updates[uid] = RigidUpdate(
                fit.shared_scale, fit.poses, tangent_frames=fit.updated_centers
            )

    if len(spheres) != 1 or len(vessels) != 1:
        return updates
    ball_id, vessel_id = spheres[0], vessels[0]
    ball = updates.get(ball_id)
    if ball is None or not ball.tangent_frames:
        return updates

    vessel = tracks[vessel_id]
    moved = refine_vessel_depth(
        vessel.surface * vessel.shared_scale,
        tracks[ball_id].surface * ball.shared_scale,
        vessel.poses,
        ball.poses,
        world_from_camera,
    )
    if moved:
        updates[vessel_id] = RigidUpdate(
            vessel.shared_scale,
            {**vessel.poses, **moved},
            contact_frames=tuple(sorted(moved)),
        )
    return updates
