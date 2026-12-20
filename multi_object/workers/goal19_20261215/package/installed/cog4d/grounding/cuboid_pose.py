"""Optional pose proposals for box-like objects seen from a single camera."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import permutations, product
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.footprint import _orient
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame

if TYPE_CHECKING:
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

Points = NDArray[np.float64]
_CORNERS = np.array(list(product([-0.5, 0.5], repeat=3)))
_ANGLES = np.arange(48) * np.pi / 24
_AXES = np.array([np.cos(_ANGLES), np.sin(_ANGLES)])


def _rim(x: Points) -> Points:
    return np.asarray(((x[:, :2] / x[:, 2:]) @ _AXES).max(0))


def _proposal(
    xyz: Points,
    rays: Points,
    rotation: Points,
    center: Points,
    dims: Points,
    cloud: Points,
    tree: cKDTree,
    seed: int,
) -> tuple[Points, Points] | None:
    from scipy.optimize import least_squares  # type: ignore[import-untyped]
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    extent = max(dims)
    noise = 0.025 * extent
    observed = _rim(rays)
    shuffled = xyz[np.random.default_rng(seed).permutation(len(xyz))]
    train, held = shuffled[:192], shuffled[192:704]
    if np.min(observed[:24] + observed[24:]) <= 0:
        return None
    ray = np.r_[_AXES @ observed / 24, 1.0]
    hull = _CORNERS * dims

    def quality(r: Points, y: Points) -> float:
        # Rank with the actual mesh and points unused by the pose fit.
        projected = cloud[:4096] @ r.T + y
        if y[2] <= extent * 0.5 or projected[:, 2].min() <= 0:
            return np.inf
        edge = abs(_rim(projected) - observed) * y[2]
        dist = tree.query((held - y) @ r)[0]
        return float(
            np.mean(np.minimum(dist, 0.10 * extent))
            + 0.6 * np.mean(np.minimum(edge, 0.12 * extent))
        )

    base = quality(rotation, center)
    if base < 0.025 * extent:
        return None

    def residual(r: Points, y: Points) -> Points:
        # Projected support and signed distance to the box boundary.
        corners = hull @ r.T + y
        if corners[:, 2].min() <= 0:
            return np.full(len(train) + 48, 1e4)
        edge = (_rim(corners) - observed) * y[2]
        gap = np.abs((train - y) @ r) - 0.5 * dims
        dist = np.linalg.norm(np.maximum(gap, 0.0), axis=1) + np.minimum(
            gap.max(1), 0.0
        )
        return np.asarray(np.r_[edge, dist * 0.6] / noise)

    def cost(r: Points, y: Points) -> float:
        v = residual(r, y)
        return float(np.mean(np.log1p(v * v)))

    seeds = [(cost(rotation, center), rotation, center)]
    for order in permutations(range(3)):
        r = rotation[:, order].copy()
        r[:, np.argmin(dims)] *= np.sign(np.linalg.det(r))
        y = ray * (np.quantile(train[:, 2], 0.10) + 0.5 * (abs(r[2]) @ dims))
        for _ in range(2):
            corners = hull @ r.T + y
            if corners[:, 2].min() <= 0:
                break
            y[:2] += (_AXES @ (observed - _rim(corners)) / 24) * y[2]
        seeds.append((cost(r, y), r, y))

    def optimize(start_r: Points, start_y: Points) -> tuple[Points, Points]:
        def decode(t: Points) -> tuple[Points, Points]:
            r = Rotation.from_rotvec(t[:3]).as_matrix() @ start_r
            return r, start_y + t[3:] * extent

        def objective(t: Points) -> Points:
            return np.asarray(np.r_[residual(*decode(t)), t * 2])

        res = least_squares(
            objective, np.zeros(6), loss="soft_l1", bounds=(-0.5, 0.5), max_nfev=22
        )
        return decode(res.x)

    best, choice = base, None
    for j in np.argsort([item[0] for item in seeds])[:2]:
        r, y = optimize(seeds[j][1], seeds[j][2])
        loss = quality(r, y)
        if loss < best:
            best, choice = loss, (r, y)
    if best > 0.85 * base or best > 0.11 * extent:
        return None
    return choice


def refine_cuboid_poses(
    surface: Points,
    scale: float,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    contours: Mapping[int, Points],
) -> dict[int, PoseState]:
    """Return updates only for supported frames with a better axis assignment.

    Supply unscaled area samples, camera-local foreground points, and mask
    boundary rays (x/z, y/z, 1) in the same camera. Keep the mesh, shared
    scale and original poses outside the returned subset. Symmetric boxes
    do not determine the signs of their axes from geometry alone.
    """
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected a positive scale")
    x = np.asarray(surface, dtype=float) * scale
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite canonical samples")
    if len(poses) < 24 or len(x) < 4096:
        return {}
    basis, center, dims = _orient(x)
    if min(dims) <= 1e-10 or min(dims[:2]) / max(dims[:2]) < 0.55:
        return {}
    cloud = (x - center) @ basis
    err = np.abs(np.max(np.abs(cloud * 2 / dims), axis=1) - 1)
    if dims[2] > 0.45 * dims[1] or np.median(err) > 0.22:
        return {}
    tree = cKDTree(cloud)
    updates = {}
    for i in sorted(set(poses) & set(frames) & set(contours)):
        frame, pose = frames[i], poses[i]
        cam = np.asarray(frame.world_from_camera, dtype=float)
        if cam.shape != (4, 4) or not np.isfinite(cam).all():
            raise ValueError("expected a finite camera transform")
        xyz = np.asarray(frame.camera_points, dtype=float)
        rays = np.asarray(contours[i], dtype=float)
        if any(z.ndim != 2 or z.shape[1] != 3 for z in (xyz, rays)):
            raise ValueError("expected Nx3 camera points and contour rays")
        if len(xyz) < 512 or len(rays) < 24:
            continue
        if not all(np.isfinite(z).all() and (z[:, 2] > 0).all() for z in (xyz, rays)):
            continue
        r = cam[:3, :3].T @ pose.rotation
        b = (pose.translation - cam[:3, 3]) @ cam[:3, :3]
        proposal = _proposal(
            xyz, rays, r @ basis, r @ center + b, dims, cloud, tree, frame.seed
        )
        if proposal is not None:
            axes, y = proposal
            rot = Rotation.from_matrix(cam[:3, :3] @ axes @ basis.T).as_matrix()
            trans = cam[:3, :3] @ y + cam[:3, 3] - rot @ center
            updates[i] = PoseState(rot, trans)
    return updates


def resolve_axis_signs(
    surface: Points, scale: float, poses: Mapping[int, PoseState]
) -> dict[int, PoseState]:
    """Choose consistent signs after axis refinement on a fixed-rate stream.

    Apply only to a track with accepted cuboid proposals. Test three proper
    half-turns against the mesh, then find a path through the admissible
    rotations. Keep the oriented bounding center fixed. Motion across gaps
    is discounted using the original frame indices. The sign penalty favors
    unchanged poses. This resolves geometry ambiguity, not texture identity.
    """
    from scipy.spatial import cKDTree

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected a positive scale")
    x = np.asarray(surface, dtype=float) * scale
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite canonical samples")
    if len(poses) < 2 or len(x) < 4096:
        return {}
    axes, center, dims = _orient(x)
    if min(dims) <= 1e-10:
        return {}
    local = (x - center) @ axes
    tree = cKDTree(local)
    transforms = [np.eye(3)]
    for axis in range(3):
        signs = -np.ones(3)
        signs[axis] = 1.0
        dist = tree.query(local[:8192] * signs)[0] / max(dims)
        if np.median(dist) < 0.015 and np.quantile(dist, 0.95) < 0.04:
            transforms.append(axes @ np.diag(signs) @ axes.T)
    if len(transforms) == 1:
        return {}
    ids = sorted(poses)
    rotations = np.stack([poses[i].rotation for i in ids])
    choices = rotations[:, None] @ np.stack(transforms)[None]
    dots = np.einsum("ntab,nsab->nts", choices[:-1], choices[1:])
    angles = np.arccos(np.clip((dots - 1) / 2, -1, 1))
    edges = np.minimum(angles, np.pi / 2) / np.diff(ids)[:, None, None]
    penalty = np.full(len(transforms), np.deg2rad(1.0))
    penalty[0] = 0
    previous = penalty
    links = []
    for edge in edges:
        cost = previous[:, None] + edge
        links.append(cost.argmin(axis=0))
        previous = cost.min(axis=0) + penalty
    path = [int(previous.argmin())]
    for link in reversed(links):
        path.append(int(link[path[-1]]))
    updates = {}
    for i, choice in zip(ids, reversed(path), strict=True):
        if choice:
            pose = poses[i]
            r = pose.rotation @ transforms[choice]
            updates[i] = PoseState(r, pose.translation + (pose.rotation - r) @ center)
    return updates
