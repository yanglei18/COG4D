"""Validate a post-solve box correction against native input silhouettes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.box_consensus import box_holdout_frames, correct_box_thickness
from cog4d.completion.registration import align_completions
from cog4d.completion.selection import _proposal_paths
from cog4d.contracts import CanonicalMeshRecord, GeometryManifest, ObjectTrackRecord
from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.grounding.trajectory_scene import TrajectorySolution
from cog4d.io.mesh import read_ascii_mesh_ply
from cog4d.pipeline.trajectory_inputs import inverse_intrinsics
from cog4d.visualization.artifacts import ArtifactLoader

Points = NDArray[np.float64]


def _silhouette(
    uv: Points, faces: NDArray[np.int64], height: int, width: int
) -> NDArray[np.bool_]:
    """Union projected triangles at pixel centers using half-open scanlines."""
    delta = np.zeros((height, width + 1), dtype=np.int32)
    # Bound temporary memory even when many triangles span the entire image.
    for start in range(0, len(faces), 1024):
        triangles = uv[faces[start : start + 1024]]
        order = np.argsort(triangles[:, :, 1], axis=1)
        a, b, c = np.take_along_axis(triangles, order[..., None], axis=1).transpose(
            1, 0, 2
        )
        top = np.ceil(a[:, 1]).clip(0, height).astype(int)
        bottom = np.ceil(c[:, 1]).clip(0, height).astype(int)
        counts = bottom - top
        idx = np.repeat(np.arange(len(top)), counts)
        if not len(idx):
            continue
        y = np.arange(len(idx)) + (top + counts - counts.cumsum())[idx]
        upper = y < b[idx, 1]

        def intersection(p: Points, q: Points, rows: NDArray[np.int64]) -> Points:
            t = (rows - p[:, 1]) / (q[:, 1] - p[:, 1])
            return np.asarray(p[:, 0] + t * (q[:, 0] - p[:, 0]))

        x1 = intersection(a[idx], c[idx], y)
        x2 = np.empty_like(x1)
        for select, p, q in ((upper, a, b), (~upper, b, c)):
            ids = idx[select]
            x2[select] = intersection(p[ids], q[ids], y[select])
        left = np.ceil(np.minimum(x1, x2)).clip(0, width).astype(int)
        right = np.ceil(np.maximum(x1, x2)).clip(0, width).astype(int)
        np.add.at(delta, (y, left), 1)
        np.add.at(delta, (y, right), -1)
    return delta[:, :-1].cumsum(axis=1) > 0


def refine_box(
    root: Path,
    geometry: GeometryManifest,
    track: ObjectTrackRecord,
    mesh: CanonicalMeshRecord,
    solution: TrajectorySolution,
    proposals: Path,
    excluded: set[int],
    *,
    seed: int = 0,
) -> tuple[Points, dict[str, Any]] | None:
    """Return accepted vertices and paired IoUs, keeping camera and poses fixed."""
    skipped, paths = _proposal_paths(proposals, geometry.sequence_id, track.track_uid)
    poses = solution.smooth()
    ids = box_holdout_frames(poses, excluded | skipped)
    if len(ids) < 6 or len(paths) < 4:
        return None
    loader = ArtifactLoader(root)
    vertices, faces, _ = read_ascii_mesh_ply(loader.path(mesh.artifact))
    key = stable_seed(seed, track.track_uid + ":geometry")
    anchor = sample_mesh_surface(vertices, faces, 32768, key)
    candidates = []
    for path in paths.values():
        v, f, _ = read_ascii_mesh_ply(path)
        samples = sample_mesh_surface(v, f, 32768, key)
        alignment = align_completions(samples, anchor)
        if alignment.error <= 0.18:
            candidates.append(alignment.apply(samples))

    observations = {o.frame_index: o for o in track.observations}
    trials: list[dict[int, float]] = []

    def score(model: Points) -> dict[int, float]:
        # Score the same precision as the exported PLY.
        model = model.astype(np.float32).astype(float)
        scores = {}
        for i in ids:
            obs = observations.get(i)
            if obs is None or obs.owned_mask is None:
                continue
            cam = geometry.frames[i]
            if cam.frame_id != obs.frame_id:
                raise ValueError("inconsistent held-out frame identity")
            mask = loader.array(obs.owned_mask)
            if mask.dtype != np.bool_ or mask.shape != cam.local_raw.shape[:2]:
                raise ValueError("expected owned boolean mask on pointmap grid")
            if not mask.any():
                continue
            inverse = inverse_intrinsics(loader.array(cam.local_raw))
            if inverse is None:
                continue
            camera = np.asarray(cam.t_world_from_camera, dtype=float)
            rotation = camera[:3, :3].T @ poses[i].rotation
            offset = camera[:3, :3].T @ (poses[i].translation - camera[:3, 3])
            xyz = model @ rotation.T + offset / solution.rigid.shared_scale
            if xyz[:, 2].min() <= 1e-4:
                continue
            projected = xyz @ np.linalg.inv(inverse)
            h, w = mask.shape
            uv = projected[:, :2] / projected[:, 2:] * [w, h] - 0.5
            if not np.isfinite(uv).all():
                continue
            pred = _silhouette(uv, faces, h, w)
            owned = mask.astype(bool, copy=False)
            scores[i] = float((pred & owned).sum() / (pred | owned).sum())
        trials.append(scores)
        return scores

    updated = correct_box_thickness(vertices.astype(float), anchor, candidates, score)
    if updated is None:
        return None
    before, after = trials
    held = sorted(before)
    return updated, {
        "before": [before[i] for i in held],
        "after": [after[i] for i in held],
        "held": held,
    }
