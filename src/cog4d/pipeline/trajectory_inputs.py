"""Bind native single-camera matches to saved dense geometry."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import CanonicalMeshRecord, GeometryManifest, ObjectTrackRecord
from cog4d.evaluation.geometry import stable_seed
from cog4d.grounding.models import HypothesisData
from cog4d.grounding.trajectory_preparation import MatchedTrack, paired_support
from cog4d.grounding.trajectory_scene import mask_contour_rays
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.visualization.artifacts import ArtifactLoader

Points = NDArray[np.float64]


def inverse_intrinsics(frame: NDArray[np.generic]) -> Points | None:
    """Fit normalized pixel-center rows to unit-Z rays from a local pointmap."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("expected a local pointmap [H, W, 3]")
    height, width = frame.shape[:2]
    xyz = np.asarray(frame, dtype=float)
    v, u = np.nonzero(np.isfinite(xyz).all(2) & (xyz[..., 2] > 0))
    if len(u) < 3:
        return None
    pixels = np.column_stack(((u + 0.5) / width, (v + 0.5) / height, np.ones(len(u))))
    points = xyz[v, u]
    xy = points[:, :2] / points[:, 2:]
    fit, _, rank, _ = np.linalg.lstsq(pixels, xy, rcond=None)
    matrix = np.column_stack((fit, [0.0, 0.0, 1.0]))
    if rank < 3 or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        return None
    return matrix


def build_matched_track(
    root: Path,
    geometry: GeometryManifest,
    track: ObjectTrackRecord,
    mesh: CanonicalMeshRecord,
    hypotheses: tuple[HypothesisData, ...],
    scale: float,
    *,
    seed: int = 0,
) -> tuple[MatchedTrack, dict[int, Points]]:
    """Use one camera for both views, keeping sparse evidence on the source only."""
    loader = ArtifactLoader(root)
    loader.path(mesh.artifact)
    observations = {o.frame_index: o for o in track.observations}
    groups: dict[int, list[HypothesisData]] = defaultdict(list)
    for h in hypotheses:
        i = h.frame_index
        if (
            h.sequence_id != geometry.sequence_id
            or h.track_uid != track.track_uid
            or i not in observations
            or i >= len(geometry.frames)
            or h.frame_id != observations[i].frame_id
            or h.frame_id != geometry.frames[i].frame_id
        ):
            raise ValueError("inconsistent trajectory match identity")
        groups[i].append(h)

    source, target, rays = {}, {}, {}
    for i, items in groups.items():
        cam = geometry.frames[i]
        owned = observations[i].owned_mask
        if owned is None:
            raise ValueError("matched frame lacks an owned mask")
        mask = loader.array(owned)
        local = loader.array(cam.local_raw)
        if mask.dtype != np.bool_ or mask.shape != local.shape[:2]:
            raise ValueError("expected owned boolean mask on pointmap grid")
        points = local[mask].astype(float)
        world = loader.array(cam.world_raw)[mask].astype(float)
        pose = np.asarray(cam.t_world_from_camera, dtype=float)
        batch = tuple(items)
        key = stable_seed(seed, f"{track.track_uid}:{i}")
        p, q = paired_support(points, points, world, batch, scale, seed=key)
        source[i] = VisibleFrame(p, pose, batch, key)
        target[i] = VisibleFrame(q, pose, (), key)
        matrix = inverse_intrinsics(local)
        if matrix is not None:
            contour = mask_contour_rays(mask.astype(bool, copy=False), matrix)
            if len(contour):
                rays[i] = contour
    return MatchedTrack(
        geometry.sequence_id, track.track_uid, mesh.artifact.sha256, source, target
    ), rays
