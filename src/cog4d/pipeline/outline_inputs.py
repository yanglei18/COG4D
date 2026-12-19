"""Conservative fixed-camera box evidence for the pre-rematch correction."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from cog4d.completion.planning import Foundation
from cog4d.completion.shape_correction import Correction, Outline, correct_shape
from cog4d.completion.silhouette_box import box_shape
from cog4d.contracts import ObjectTrackRecord
from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.grounding.models import PoseState, TrackGroundingSolution
from cog4d.grounding.planar import _face
from cog4d.io.artifacts import sha256_file
from cog4d.pipeline.trajectory_inputs import inverse_intrinsics

Points = NDArray[np.float64]


def _rgb(run: Foundation, i: int) -> NDArray[np.uint8]:
    frame = run.sequence.frames[i]
    path = Path(frame.rgb_path).expanduser()
    if sha256_file(path) != frame.sha256:
        raise ValueError("RGB input hash mismatch")
    with Image.open(path) as image:
        if image.size != (frame.width, frame.height):
            raise ValueError("RGB input size mismatch")
        grid = run.geometry.frames[i].processed_resolution
        return np.asarray(image.convert("RGB").resize(grid), dtype=np.uint8)


def _support_normal(
    run: Foundation,
    indices: list[int],
    poses: dict[int, PoseState],
    scales: dict[int, float],
    samples: Points,
    seed: int,
) -> Points | None:
    """Require fixed background features and repeated contact with the same plane."""
    cv = import_module("cv2")
    rng = np.random.default_rng(seed)
    normals = []
    offsets = []
    # Probe separated training views only, leaving validation masks untouched.
    probes = [indices[j] for j in np.linspace(0, len(indices) - 1, 5).astype(int)]
    for i in probes:
        cam = run.geometry.frames[i]
        local = run.loader.array(cam.local_raw).astype(float)
        valid = run.loader.array(cam.validity_mask)
        if valid.dtype != np.bool_:
            raise ValueError("expected boolean geometry validity")
        background = (
            valid.astype(bool) & np.isfinite(local).all(2) & (local[..., 2] > 0)
        )
        for track in run.tracks.tracks:
            obs = next((o for o in track.observations if o.frame_index == i), None)
            if obs is None:
                continue
            artifact = obs.raw_mask or obs.owned_mask
            if artifact is not None:
                mask = run.loader.array(artifact)
                if mask.dtype != np.bool_ or mask.shape != background.shape:
                    raise ValueError("invalid foreground mask")
                background[mask] = False
        gray = cv.cvtColor(_rgb(run, i), cv.COLOR_RGB2GRAY)
        if i == probes[0]:
            reference = gray
            features = cv.goodFeaturesToTrack(
                gray, 256, 0.01, 5, mask=background.astype(np.uint8)
            )
            if features is None or len(features) < 24:
                return None
        else:
            if gray.shape != reference.shape:
                return None
            moved, status, _ = cv.calcOpticalFlowPyrLK(reference, gray, features, None)
            x, y = features[:, 0].astype(int).T
            common = background[y, x]
            stable = (status[:, 0] > 0) & (
                np.linalg.norm(moved - features, axis=2)[:, 0] < 1
            )
            if common.sum() < 24 or stable[common].mean() < 0.8:
                return None

        pose = poses[i]
        obj = (samples @ pose.rotation.T + pose.translation) * scales[i]
        center = obj.mean(0)
        diameter = 2 * float(np.linalg.norm(obj - center, axis=1).max())
        points = local[background]
        points = points[np.linalg.norm(points - center, axis=1) < diameter]
        if len(points) < 256:
            return None
        face = _face(points[rng.permutation(len(points))[:2048]], diameter, rng)
        if face is None:
            return None
        normal = face.axes[:, 0]
        if normal @ face.center < 0:
            normal = -normal
        offset = float(normal @ face.center)
        if abs(np.quantile(obj @ normal, 0.995) - offset) > 0.05 * diameter:
            return None
        normals.append(normal)
        offsets.append(offset)
    direction = np.mean(normals, axis=0)
    if np.linalg.norm(direction) < 0.99 or np.ptp(offsets) > 0.05 * diameter:
        return None
    direction /= np.linalg.norm(direction)
    if np.min(np.asarray(normals) @ direction) < np.cos(np.deg2rad(5)):
        return None
    return np.asarray(direction, dtype=float)


def correct_box_outline(
    run: Foundation,
    track: ObjectTrackRecord,
    vertices: Points,
    faces: NDArray[np.int64],
    solution: TrackGroundingSolution,
    excluded: set[int],
    *,
    seed: int = 0,
) -> Correction | None:
    """Use preliminary poses only, and return no update on insufficient support."""
    if (
        solution.sequence_id != run.sequence.sequence_id
        or solution.track_uid != track.track_uid
    ):
        raise ValueError("inconsistent outline match identity")
    if not solution.converged or len(solution.observations) < 24:
        return None
    key = stable_seed(seed, track.track_uid + ":geometry")
    samples = sample_mesh_surface(vertices, faces, 32768, key)
    shape = box_shape(samples)
    if shape is None:
        return None
    observations = {o.frame_index: o for o in track.observations}
    poses, scales = {}, {}
    reference = None
    for item in solution.observations:
        i = item.frame_index
        if i in excluded:
            continue
        obs = observations[i]
        cam = run.geometry.frames[i]
        if cam.frame_id != item.frame_id or obs.frame_id != item.frame_id:
            raise ValueError("inconsistent outline frame")
        if obs.owned_mask is None or obs.touches_border:
            continue
        scale = item.scale if item.scale is not None else solution.shared_scale
        camera = np.asarray(cam.t_world_from_camera, dtype=float)
        if reference is None:
            reference = camera
        relative = reference[:3, :3].T @ camera[:3, :3]
        drift = np.linalg.norm(camera[:3, 3] - reference[:3, 3])
        rotated = np.trace(relative) < 1 + 2 * np.cos(np.deg2rad(1))
        if rotated or drift > 0.02 * scale * max(shape.size):
            return None
        rotation = camera[:3, :3].T
        poses[i] = PoseState(
            rotation @ item.pose.rotation,
            rotation @ (item.pose.translation - camera[:3, 3]) / scale,
        )
        scales[i] = scale
    train = [i for i in poses if i // 10 % 3 != 1]
    if len(poses) < 24 or len(train) < 5:
        return None
    normal = _support_normal(run, train, poses, scales, samples, key)
    if normal is None:
        return None
    cv = import_module("cv2")
    outlines = {}
    for i in poses:
        owned = observations[i].owned_mask
        assert owned is not None
        mask = run.loader.array(owned)
        cam = run.geometry.frames[i]
        if mask.dtype != np.bool_ or mask.shape != cam.local_raw.shape[:2]:
            raise ValueError("invalid outline mask")
        contours = cv.findContours(
            mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE
        )[0]
        if not contours:
            continue
        contour = max(contours, key=cv.contourArea)
        matrix = inverse_intrinsics(run.loader.array(cam.local_raw))
        if matrix is not None:
            outlines[i] = Outline(
                contour[:, 0].astype(float), matrix, cam.processed_resolution
            )
    return correct_shape(
        vertices,
        samples,
        normal=normal,
        outlines=outlines,
        poses=poses,
        completion_frames=excluded,
        load_rgb=lambda i: _rgb(run, i),
    )
