"""Optional pose stabilization for thin rigid objects with a rectangular face."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState

Points = NDArray[np.float64]


@dataclass(frozen=True)
class Face:
    center: Points
    axes: Points
    spans: Points
    support: float


def _face(x: Points, diameter: float, rng: np.random.Generator) -> Face | None:
    # Estimate the visible support plane even if a second object covers an edge.
    triangles = x[rng.integers(len(x), size=(96, 3))]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1)
    usable = length > 1e-4 * diameter**2
    if not usable.any():
        return None
    n = normals[usable] / length[usable, None]
    mask = np.abs(x @ n.T - np.sum(a[usable] * n, axis=1)) < 0.02 * diameter
    region = x[mask[:, mask.sum(0).argmax()]]
    if len(region) < 0.5 * len(x):
        return None
    center = region.mean(0)
    eig, basis = np.linalg.eigh(np.cov(region.T))
    if eig[1] < 0.005 * diameter**2 or eig[0] > 0.03 * eig[1]:
        return None
    # Minimum-area rectangle in the plane. The PCA axes alone can be biased
    # by the silhouette of an occluder.
    uv = (region - center) @ basis[:, 1:]
    theta = np.deg2rad(np.arange(0, 180, 2))
    dirs = np.stack([np.cos(theta), np.sin(theta)])
    lo, hi = np.quantile(uv @ dirs, [0.005, 0.995], axis=0)
    lengths = hi - lo
    j = int(np.argmin(lengths[:45] * lengths[45:]))
    idx = np.array([j, j + 45])
    idx = idx[np.argsort(lengths[idx])]
    axes = basis[:, 1:] @ dirs[:, idx]
    origin = center + axes @ ((lo[idx] + hi[idx]) / 2)
    return Face(
        origin, np.column_stack([basis[:, 0], axes]), lengths[idx], len(region) / len(x)
    )


@dataclass(frozen=True)
class PlanarUpdate:
    poses: dict[int, PoseState]
    axis_transform: Points
    center: Points
    supported: tuple[int, ...]
    errors: tuple[float, float, float]
    recovered: tuple[int, ...] = ()


def _face_and_check(
    points: Points, spans: Points, seed: int, frame: int
) -> tuple[Face, Points] | None:
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx3 visible points")
    if len(points) < 256:
        return None
    rng = np.random.default_rng([seed, frame])
    x = points[rng.permutation(len(points))[:2048]]
    split = len(x) // 4
    face = _face(x[split:], float(spans[-1]), rng)
    if face is None or np.any(np.abs(face.spans / spans[1:] - 1) > 0.3):
        return None
    return face, x[:split]


def _face_pose(
    face: Face,
    camera: Points,
    hint: Points,
    spans: Points,
    basis: Points,
    center: Points,
) -> PoseState | None:
    if camera.shape != (3,) or not np.isfinite(camera).all():
        raise ValueError("Expected finite world camera centers")
    n = face.axes[:, 0]
    direction = camera - face.center
    if abs(n @ direction) < 0.25 * np.linalg.norm(direction):
        return None
    origin = face.center - np.sign(n @ direction) * n * spans[0] / 2
    rotations = (
        face.axes @ np.diag(signs) @ basis.T for signs in product((-1, 1), repeat=3)
    )
    rotation = min(
        (r for r in rotations if np.linalg.det(r) > 0),
        key=lambda r: np.linalg.norm(r - hint),
    )
    return PoseState(rotation, origin - rotation @ center)


def refine_planar_track(
    surface: Points,
    observations: Mapping[int, Points],
    cameras: Mapping[int, Points],
    original: Mapping[int, PoseState],
    training: set[int],
    *,
    seed: int = 0,
    fallback_observations: Mapping[int, Points] | None = None,
) -> PlanarUpdate | None:
    """Fit a shared rectangle and per-frame poses from existing input supports.

    Supply area samples in scaled canonical units and world-space observations
    and camera centers. Preserve thickness, full mesh topology, shared scale
    and unsupported poses. The estimated in-plane correction is returned
    separately and must be applied around center before using the new poses.
    No missing observations are created. Requires SciPy for held-out validation.

    Optionally supply additional owned, finite, positive-depth world points
    for existing poses where the strict face fit failed. These points cannot
    change the track-level decision, mesh correction or accepted poses.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if surface.ndim != 2 or surface.shape[1] != 3 or not np.isfinite(surface).all():
        raise ValueError("Expected finite Nx3 surface samples")
    if len(surface) < 128:
        return None
    eig, basis = np.linalg.eigh(np.cov(surface.T))
    lo, hi = np.quantile(surface @ basis, [0.005, 0.995], axis=0)
    spans = hi - lo
    if (
        eig[0] <= 0
        or spans[0] > 0.25 * spans[1]
        or spans[1] > 0.95 * spans[2]
        or spans[1] < 0.4 * spans[2]
    ):
        return None
    center = basis @ ((lo + hi) / 2)
    normalized = (surface - center) @ basis / spans
    if np.median(np.abs(np.max(np.abs(normalized), axis=1) - 0.5)) > 0.04:
        return None
    faces: dict[int, Face] = {}
    checks = {}
    for i in sorted(observations.keys() & original.keys() & cameras.keys()):
        if cameras[i].shape != (3,) or not np.isfinite(cameras[i]).all():
            raise ValueError("Expected finite world camera centers")
        fit = _face_and_check(observations[i], spans, seed, i)
        if fit is not None:
            faces[i], checks[i] = fit
    fits = [f.spans for i, f in faces.items() if i in training]
    valid = sorted(faces.keys() - training)
    if len(fits) < 10 or len(valid) < 5 or len(faces) < 0.8 * len(original):
        return None
    size = np.median(fits, axis=0)
    if np.any(np.abs(size / spans[1:] - 1) > 0.15):
        return None
    # Preserve opposite, potentially invisible, surfaces along the thin axis.
    correction = basis @ np.diag([1.0, *(size / spans[1:])]) @ basis.T
    poses = dict(original)
    previous = None
    for i, face in faces.items():
        hint = poses[i].rotation
        if previous is not None and previous == i - 1:
            hint = poses[previous].rotation
        pose = _face_pose(face, cameras[i], hint, spans, basis, center)
        if pose is None:
            continue
        poses[i] = pose
        previous = i
    updated = tuple(i for i in faces if poses[i] is not original[i])
    if len(updated) < 0.8 * len(original):
        return None

    def errors(states: Mapping[int, PoseState], mesh: Points) -> Points:
        tree = cKDTree(mesh)
        return np.array(
            [
                np.mean(
                    np.minimum(
                        tree.query(
                            (checks[i] - states[i].translation) @ states[i].rotation
                        )[0],
                        0.15 * spans[-1],
                    )
                )
                for i in valid
            ]
        )

    baseline = errors(original, surface)
    rigid = errors(poses, surface)
    adjusted = errors(poses, (surface - center) @ correction + center)
    if np.median(rigid) >= 0.95 * np.median(baseline) or (
        3 * np.sum(rigid < baseline) < 2 * len(valid)
    ):
        return None
    if np.median(adjusted) >= 0.95 * np.median(rigid) or (
        3 * np.sum(adjusted < rigid) < 2 * len(valid)
    ):
        correction = np.eye(3)
    recovered: list[int] = []
    if fallback_observations:
        tree = cKDTree((surface - center) @ correction + center)
        accepted = set(updated)
        eligible = fallback_observations.keys() & original.keys() & cameras.keys()
        for i in sorted(eligible - accepted):
            fit = _face_and_check(fallback_observations[i], spans, seed, i)
            if fit is None:
                continue
            face, held = fit
            hint = poses[i - 1].rotation if i - 1 in accepted else original[i].rotation
            pose = _face_pose(face, cameras[i], hint, spans, basis, center)
            if pose is None:
                continue
            old = (held - original[i].translation) @ original[i].rotation
            new = (held - pose.translation) @ pose.rotation
            if np.median(tree.query(new)[0]) < 0.95 * np.median(tree.query(old)[0]):
                poses[i] = pose
                accepted.add(i)
                recovered.append(i)
        updated = tuple(sorted(accepted))
    return PlanarUpdate(
        poses,
        correction,
        center,
        updated,
        (
            float(np.median(baseline)),
            float(np.median(rigid)),
            float(np.median(adjusted)),
        ),
        tuple(recovered),
    )
