"""Joint mask-pose priors and original feature hypotheses, without synthetic matches."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.full_config import GroundingConfig
from cog4d.grounding.geometry import huber_cost
from cog4d.grounding.models import HypothesisData, PoseState
from cog4d.grounding.optimizer import (
    _initialize_assignments,
    _select_state_conditioned,
    _validate_and_group,
)
from cog4d.grounding.path_selection import select_trajectory_conditioned

Array = NDArray[np.float64]


@dataclass(frozen=True)
class MaskPrior:
    pose: PoseState
    median_error: float


@dataclass(frozen=True)
class JointResult:
    scale: float
    poses: dict[int, PoseState]
    selected: dict[int, HypothesisData]
    history: list[dict[str, Any]]
    eligible_count: int
    converged: bool


def _robust(v: Array, delta: float) -> Array:
    """Vector residual whose half squared norm is the radial Huber loss."""
    lengths = np.linalg.norm(v, axis=1, keepdims=True)
    return np.asarray(
        v * np.sqrt(2 * huber_cost(lengths, delta)) / np.maximum(lengths, 1e-30),
        dtype=float,
    )


def solve_mask_joint(
    hypotheses: tuple[HypothesisData, ...],
    priors: dict[int, MaskPrior],
    initial: dict[int, PoseState],
    mask_scale: float,
    vertices: Array,
    timestamps: Array,
    config: GroundingConfig,
) -> JointResult:
    """Alternate original candidate selection and sparse trust-region steps.

    The dense registration term penalizes the RMS displacement of the
    canonical mesh under two similarity transforms. Its exact sufficient
    statistics are the mean and covariance, not fabricated feature pairs.
    """
    from scipy.optimize import least_squares  # type: ignore[import-untyped]
    from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    if config.scale_mode != "shared" or not config.reassign_hypotheses:
        raise ValueError("requires shared scale and state-conditioned reassignment")
    if not priors or not np.isfinite(mask_scale) or mask_scale <= 0:
        raise ValueError("requires mask poses and positive finite mask scale")
    grouped, selected, _ = _initialize_assignments(
        _validate_and_group(hypotheses, config.min_correspondences), config
    )
    if set(grouped) != set(initial):
        raise ValueError("eligible feature frames disagree with original trajectory")
    indices = sorted(set(grouped) | set(priors))
    n = len(indices)
    if indices[0] < 0 or indices[-1] >= len(timestamps):
        raise ValueError("frame outside sequence")
    pos = {i: j for j, i in enumerate(indices)}
    dt = np.diff(timestamps[indices])[:, None]
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError("timestamps must increase strictly")
    pose = {i: priors[i].pose if i in priors else initial[i] for i in indices}
    scale = float(np.clip(mask_scale, config.scale_min, config.scale_max))
    ids = np.array([pos[i] for i in priors])
    mr = np.stack([p.pose.rotation for p in priors.values()])
    mt = np.stack([p.pose.translation for p in priors.values()])
    errors = np.array([p.median_error for p in priors.values()])
    if not np.all(np.isfinite(errors) & (errors >= 0)):
        raise ValueError("invalid mask registration residual")
    # Inverse variance relative to the Huber transition; cap information
    # at 25 independent observations for highly correlated dense pixels.
    info = np.minimum(5.0, config.huber_delta / np.maximum(errors, 1e-12))[:, None]
    mean = vertices.mean(0)
    eigen, basis = np.linalg.eigh(np.cov(vertices.T, bias=True))
    covariance_root = basis * np.sqrt(np.maximum(0, eigen))
    feature_indices = tuple(sorted(grouped))
    history = []
    converged = False

    def step(iteration: int) -> bool:
        nonlocal scale, pose, selected
        selector = (
            select_trajectory_conditioned
            if config.selection_algorithm == "trajectory_conditioned_viterbi_v1"
            else _select_state_conditioned
        )
        updated = selector(
            grouped=grouped,
            frame_indices=feature_indices,
            scale=scale,
            poses=tuple(pose[i] for i in feature_indices),
            config=config,
        )

        def feature_cost(items: dict[int, HypothesisData]) -> float:
            total = 0.0
            for i, h in items.items():
                p = pose[i]
                v = (
                    scale * (h.canonical_points @ p.rotation.T)
                    + p.translation
                    - h.scene_points
                )
                loss = huber_cost(np.linalg.norm(v, axis=1), config.huber_delta)
                total += (
                    h.observation_confidence
                    * float(h.weights @ loss)
                    / (float(h.weights.sum()) + 1e-12)
                )
            return total

        if feature_cost(updated) > feature_cost(selected):
            updated = selected
        changes = sum(updated[i] is not selected[i] for i in grouped)
        selected = updated
        src = np.concatenate([h.canonical_points for h in selected.values()])
        dst = np.concatenate([h.scene_points for h in selected.values()])
        w = np.sqrt(
            np.concatenate(
                [
                    h.observation_confidence * h.weights / (h.weights.sum() + 1e-12)
                    for h in selected.values()
                ]
            )
        )[:, None]
        fid = np.repeat(
            [pos[i] for i in selected], [len(h.weights) for h in selected.values()]
        )
        r0 = np.stack([pose[i].rotation for i in indices])
        t0 = np.stack([pose[i].translation for i in indices])

        def unpack(x: Array) -> tuple[float, Array, Array]:
            changeset = x[1:].reshape(n, 6)
            return (
                float(x[0]),
                Rotation.from_rotvec(changeset[:, :3]).as_matrix() @ r0,
                t0 + changeset[:, 3:],
            )

        def terms(x: Array) -> tuple[Array, ...]:
            s, r, t = unpack(x)
            diff = s * np.einsum("ijk,ik->ij", r[fid], src) + t[fid] - dst
            feature = w * _robust(diff, config.huber_delta)
            linear = s * r[ids] - mask_scale * mr
            center = linear @ mean + t[ids] - mt
            rms = np.column_stack(
                (center, (linear @ covariance_root).reshape(len(ids), 9))
            )
            mask = info * _robust(rms, config.huber_delta)
            if n < 3:
                return feature, mask, np.empty((0, 3)), np.empty((0, 3))
            ang = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec()
            trans = np.diff(np.diff(t, axis=0) / dt, axis=0)
            rot = np.diff(ang / dt, axis=0)
            return (
                feature,
                mask,
                np.sqrt(config.temporal_translation_weight)
                * _robust(trans, config.temporal_translation_delta),
                np.sqrt(config.temporal_rotation_weight)
                * _robust(rot, config.temporal_rotation_delta),
            )

        def residual(x: Array) -> Array:
            return np.concatenate([a.ravel() for a in terms(x)])

        def costs(x: Array) -> dict[str, float]:
            return {
                k: float(np.sum(v * v) / 2)
                for k, v in zip(
                    ("feature", "mask", "translation", "rotation"),
                    terms(x),
                    strict=True,
                )
            }

        # One scale column, six local coordinates per pose, three-frame
        # temporal stencils. No dense sequence-sized Jacobian is materialized.
        data_frames = np.repeat(
            np.concatenate([fid, ids]),
            np.concatenate([np.full(len(fid), 3), np.full(len(ids), 12)]),
        )
        data_cols = np.column_stack(
            (
                np.zeros(len(data_frames), dtype=int),
                1 + 6 * data_frames[:, None] + np.arange(6),
            )
        )
        time_cols = (
            1
            + 6 * np.tile(np.repeat(np.arange(max(0, n - 2)), 3), 2)[:, None]
            + np.arange(18)
        )
        cols = np.concatenate((data_cols.ravel(), time_cols.ravel()))
        ptr = np.cumsum([0] + [7] * len(data_cols) + [18] * len(time_cols))
        pattern = csr_matrix(
            (np.ones(len(cols)), cols, ptr), shape=(len(ptr) - 1, 1 + 6 * n)
        )
        start = np.zeros(1 + 6 * n)
        start[0] = scale
        lower = np.full_like(start, -np.inf)
        upper = np.full_like(start, np.inf)
        lower[0], upper[0] = config.scale_min, config.scale_max
        fit = least_squares(
            residual,
            start,
            jac_sparsity=pattern,
            bounds=(lower, upper),
            max_nfev=5,
            tr_options={"maxiter": 80},
            ftol=config.convergence_tolerance,
        )
        before, after = costs(start), costs(fit.x)
        if (
            not np.isfinite(fit.cost)
            or sum(after.values()) > sum(before.values()) + 1e-10
        ):
            raise ValueError("non-monotone joint step")
        history.append(
            dict(
                iteration=iteration + 1,
                reassigned=changes,
                before=before,
                after=after,
                nfev=int(fit.nfev),
            )
        )
        scale, r, t = unpack(fit.x)
        pose = {i: PoseState(r[j], t[j]) for j, i in enumerate(indices)}
        return not changes and (
            sum(before.values()) - sum(after.values())
            <= config.convergence_tolerance * max(sum(before.values()), 1e-12)
        )

    for iteration in range(config.max_iterations):
        if step(iteration):
            converged = True
            break
    return JointResult(
        scale, pose, selected, history, sum(map(len, grouped.values())), converged
    )
