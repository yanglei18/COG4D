"""Rank completed surfaces using held-out input points and image contours."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from cog4d.completion.consensus import Points, ShapeChoice, _points
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_mask import _rim
from cog4d.grounding.visible_track import VisibleFrame


def select_projected_shape(
    surfaces: Mapping[str, Points],
    poses: Mapping[int, PoseState],
    validation: Mapping[int, VisibleFrame],
    *,
    anchor: str,
) -> ShapeChoice:
    """Compare area samples at fixed world poses and shared scene scale.

    Supply equally sized, randomly ordered samples already multiplied by
    the track scale. Each validation mask must be sampled independently of
    the frames used to generate or fit the alternatives. An object may
    cover only part of the image. Severe truncation can bias the contours.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if anchor not in surfaces:
        raise ValueError("Missing anchor mesh")
    points = {name: _points(x) for name, x in surfaces.items()}
    if len({len(x) for x in points.values()}) != 1 or len(points[anchor]) < 4096:
        raise ValueError("Expected equal surface samples with at least 4096 points")
    if not set(validation).issubset(poses) or any(i < 0 for i in validation):
        raise ValueError("Each validation frame needs an existing pose")
    trees = {name: cKDTree(v) for name, v in points.items()}
    errors: dict[str, list[float]] = {name: [] for name in points}
    for i in sorted(validation):
        frame, pose = validation[i], poses[i]
        transform = np.asarray(frame.world_from_camera, dtype=float)
        if (
            transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
        ):
            raise ValueError("Invalid camera transform")
        axes = transform[:3, :3]
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4) or (
            np.linalg.det(axes) <= 0
        ):
            raise ValueError("Expected a proper camera rotation")
        xyz = np.asarray(frame.camera_points, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Expected camera XYZ")
        x = xyz[np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)][:2048]
        if len(x) < 512:
            continue
        t = (pose.translation - transform[:3, 3]) @ axes
        rotation = axes.T @ pose.rotation
        local = (x - t) @ rotation
        rim = _rim(x)
        depth = float(np.median(x[:, 2]))
        for name, v in points.items():
            # Keep the same frame denominator for every candidate.
            if np.min(v @ rotation[2] + t[2]) <= 0:
                if name == anchor:
                    return ShapeChoice(anchor, 0, {}, {}, "invalid_anchor_depth")
                errors.pop(name, None)
                continue
            if name not in errors:
                continue
            projected = v[:4096] @ rotation.T + t
            distance = trees[name].query(local)[0].mean()
            # Convert angular slope error to the scene units used for XYZ.
            contour = depth * np.mean(np.abs(_rim(projected) - rim))
            errors[name].append(float(distance + contour))
    count = len(errors[anchor])
    if count < 5:
        return ShapeChoice(anchor, count, {}, {}, "insufficient_support")
    values = {name: np.asarray(v) for name, v in errors.items()}
    medians = {name: float(np.median(v)) for name, v in values.items()}
    wins = {name: int((v < values[anchor]).sum()) for name, v in values.items()}
    eligible = [
        name
        for name, score in medians.items()
        if score < 0.95 * medians[anchor] and 3 * wins[name] >= 2 * count
    ]
    best = min(eligible, key=lambda k: (medians[k], k), default=anchor)
    return ShapeChoice(
        best, count, medians, wins, "consensus" if eligible else "retain_anchor"
    )
