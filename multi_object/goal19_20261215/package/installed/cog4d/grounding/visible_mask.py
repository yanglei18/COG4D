"""Optional camera-space refinement for a mask-supported grounded pose.

Inputs are positive-Z camera XYZ and scaled canonical vertices. Supply one
shared scale outside this solver. No fabricated feature matches or new poses.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding.models import PoseState

Points = NDArray[np.float64]
_ANGLES = np.arange(32) * (2 * np.pi / 32)
_NORMALS = np.column_stack([np.cos(_ANGLES), np.sin(_ANGLES)])


@dataclass(frozen=True)
class MaskUpdate:
    pose: PoseState
    before: float
    after: float
    step: int


def _rim(x: Points) -> Points:
    """Approximate angular support function with a robust extreme quantile."""
    return np.asarray(
        np.quantile((x[:, :2] / x[:, 2:]) @ _NORMALS.T, 0.995, axis=0), dtype=float
    )


def _surface(vertices: Points, pose: PoseState) -> Points:
    return vertices @ pose.rotation.T + pose.translation


def refine_visible_pose(
    vertices: Points, pose: PoseState, observed: Points, *, seed: int = 0
) -> MaskUpdate | None:
    """Align projected support lines and 3D samples, checking disjoint rays.

    Hold near-isotropic mesh rotation fixed. The input pose competes with
    all iterations on the same held-out quarter of the mask. Returned costs
    are in scene units. None denotes insufficient data or unreliable depth.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 3
        or not np.isfinite(vertices).all()
        or observed.ndim != 2
        or observed.shape[1] != 3
    ):
        raise ValueError("expected finite mesh vertices and XYZ observations")
    cloud = observed[np.isfinite(observed).all(axis=1) & (observed[:, 2] > 0)]
    if len(cloud) < 256 or len(vertices) < 24:
        return None
    rng = np.random.default_rng(seed)
    cloud = cloud[rng.permutation(len(cloud))[:2048]]
    valid = cloud[::4]
    train = cloud[np.arange(len(cloud)) % 4 != 0]
    mesh = vertices[rng.choice(len(vertices), min(4096, len(vertices)), replace=False)]
    center = mesh.mean(0)
    eig = np.linalg.eigvalsh(np.cov(mesh.T))
    if eig[1] <= 0:
        return None
    fixed = eig[0] > 0.6 * eig[-1]
    size = float(np.sqrt(eig.sum()))
    initial = _surface(mesh, pose)
    if initial[:, 2].min() <= 0:
        return None
    z = float(np.median(train[:, 2]))
    if np.linalg.norm(np.median(train, axis=0) - initial.mean(0)) > 2 * size:
        return None
    tree = cKDTree(mesh)
    rim = _rim(train)
    check = _rim(valid)
    # A support line n.u = h backprojects to the plane (n_x,n_y,-h).X = 0.
    planes = np.column_stack([_NORMALS, -rim])

    def cost(p: PoseState) -> float:
        x = _surface(mesh, p)
        if x[:, 2].min() <= 0:
            return float("inf")
        d = tree.query((valid - p.translation) @ p.rotation)[0]
        return float(
            np.mean(np.minimum(d, size)) + z * np.mean(np.abs(_rim(x) - check))
        )

    before = cost(pose)
    best = MaskUpdate(pose, before, before, 0)
    current = pose
    for step in range(1, 13):
        x = _surface(mesh, current)
        pivot = x.mean(0)
        # Average a thin strip near each silhouette tangent for stability.
        proj = (x[:, :2] / x[:, 2:]) @ _NORMALS.T
        extreme = np.argpartition(proj, -24, axis=0)[-24:]
        edge = x[extreme].mean(axis=0)
        jac = np.column_stack([planes, np.cross(edge - pivot, planes) / size])
        delta = (rim - _rim(x)) * edge[:, 2]
        dist, idx = tree.query((train - current.translation) @ current.rotation)
        matched = x[idx]
        diff = train - matched
        normal = diff / np.maximum(dist[:, None], 1e-12)
        geo = np.column_stack([normal, np.cross(matched - pivot, normal) / size])
        # Balance silhouette and geometric residuals independently of density.
        weights = np.minimum(1.0, 0.2 * size / np.maximum(np.abs(delta), 1e-12)) / len(
            delta
        )
        w = np.minimum(1.0, 0.2 * size / np.maximum(dist, 1e-12)) / len(train)
        h = jac.T @ (weights[:, None] * jac) + geo.T @ (w[:, None] * geo)
        b = jac.T @ (weights * delta) + geo.T @ (w * dist)
        dim = 3 if fixed else 6
        dx = np.linalg.solve(h[:dim, :dim] + 0.05 * np.eye(dim), b[:dim])
        angle = np.zeros(3) if fixed else dx[3:] / size
        rot = Rotation.from_rotvec(angle).as_matrix() @ current.rotation
        candidate = PoseState(rot, pivot + dx[:3] - rot @ center)
        moved = _surface(mesh, candidate)
        if (
            np.linalg.norm(moved.mean(0) - initial.mean(0)) > 0.5 * size
            or np.linalg.norm(rot - pose.rotation) > 0.6
            or moved[:, 2].min() <= 0
        ):
            break
        current = candidate
        loss = cost(candidate)
        if loss < best.after:
            best = MaskUpdate(candidate, before, loss, step)
    return best


def smooth_mask_updates(
    poses: list[PoseState], candidates: list[PoseState | None], center: Points
) -> list[PoseState]:
    """Smooth corrections in a common frame for a consecutive, uniform track.

    Pass None for all unsupported or rejected updates. These frames stay
    fixed. Penalize second differences of center shifts and rotation vectors
    without smoothing or filling the underlying trajectory itself.
    """
    from scipy.linalg import solveh_banded  # type: ignore[import-untyped]
    from scipy.spatial.transform import Rotation

    n = len(poses)
    if n != len(candidates) or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("expected aligned poses and finite scaled mesh center")
    if n < 3:
        return [p if c is None else c for p, c in zip(poses, candidates, strict=True)]
    shifts = np.zeros((n, 6))
    free = np.array([c is not None for c in candidates])
    for i, (p, c) in enumerate(zip(poses, candidates, strict=True)):
        if c is not None:
            shifts[i, :3] = (
                c.translation - p.translation + (c.rotation - p.rotation) @ center
            )
            shifts[i, 3:] = Rotation.from_matrix(c.rotation @ p.rotation.T).as_rotvec()
    # I + 16 D2.T D2 in lower banded storage, with locked variables removed.
    bands = np.zeros((3, n))
    bands[0] = 1
    for i, w in enumerate((1, -2, 1)):
        for j, v in enumerate((1, -2, 1)):
            if i >= j:
                bands[i - j, j : j + n - 2] += 16 * w * v
    for k in (1, 2):
        bands[k, : n - k] *= free[k:] & free[:-k]
    offsets = solveh_banded(bands, shifts, lower=True)
    result = []
    for i, p in enumerate(poses):
        if not free[i]:
            result.append(p)
            continue
        rotation = Rotation.from_rotvec(offsets[i, 3:]).as_matrix() @ p.rotation
        result.append(
            PoseState(
                rotation,
                p.translation + offsets[i, :3] + (p.rotation - rotation) @ center,
            )
        )
    return result
