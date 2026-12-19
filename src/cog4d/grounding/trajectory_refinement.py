"""Reconsider render hypotheses against the visible foreground and a rigid track."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from cog4d.grounding import dense_refinement as dense
from cog4d.grounding.geometry import robust_rigid_fit, rotate_points
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame

Points = NDArray[np.float64]


@dataclass(frozen=True)
class Proposal:
    pose: PoseState
    cost: float
    source: str


def path_costs(
    options: list[list[Proposal]], center: Points, span: float, times: Points
) -> list[Points]:
    """Constant-velocity costs in dimensionless center and rotation distances."""
    if (
        len(times) != len(options)
        or times.ndim != 1
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("expected strictly increasing finite observation times")
    if not np.isfinite(span) or span <= 0:
        raise ValueError("expected a positive object size")
    if len(options) < 3:
        return []
    dt = np.diff(times)
    dt = dt / np.median(dt)
    feature = []
    for group in options:
        feature.append(
            np.array(
                [
                    np.r_[
                        (a.pose.translation + a.pose.rotation @ center) / span,
                        a.pose.rotation.ravel() * 0.2,
                    ]
                    for a in group
                ]
            )
        )
    penalties = []
    for j in range(1, len(options) - 1):
        a, b, c = feature[j - 1 : j + 2]
        prev = (b[None, :, :] - a[:, None, :]) / dt[j - 1]
        nxt = (c[None, :, :] - b[:, None, :]) / dt[j]
        gap = np.linalg.norm(nxt[None, :, :, :] - prev[:, :, None, :], axis=-1)
        penalties.append(0.012 * np.minimum(1.0, np.maximum(0.0, gap - 0.025) / 0.25))
    return penalties


def shortest(costs: list[Points], penalties: list[Points]) -> list[int]:
    """Minimize per-observation costs plus a cost for each consecutive triple."""
    if len(penalties) != max(0, len(costs) - 2):
        raise ValueError("one penalty per observation triple required")
    if any(x.ndim != 1 or not len(x) or not np.isfinite(x).all() for x in costs):
        raise ValueError("each observation needs finite proposal costs")
    if len(costs) < 3:
        return [int(np.argmin(v)) for v in costs]
    energy = costs[0][:, None] + costs[1][None, :]
    back = []
    for i, p in enumerate(penalties):
        if p.shape != (*energy.shape, len(costs[i + 2])) or not np.isfinite(p).all():
            raise ValueError("penalty dimensions must match adjacent observations")
        summed = energy[:, :, None] + p
        back.append(np.argmin(summed, axis=0))
        energy = np.min(summed, axis=0) + costs[i + 2][None, :]
    a, b = np.unravel_index(np.argmin(energy), energy.shape)
    rev = [int(b), int(a)]
    for prev in reversed(back):
        rev.append(int(prev[rev[-1], rev[-2]]))
    return rev[::-1]


def _proposals(
    surface: Points,
    scale: float,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    source_cameras: Mapping[int, Points],
    source_scales: Mapping[int, float],
    depth_factor: float,
    huber_delta: float = 0.05,
) -> dict[int, list[Proposal]]:
    """Supply input-only mask points in camera units, excluding feature endpoints.

    Poses and scale describe a previously fitted track in the target system.
    Only rotations of the sparse fits move from source to target cameras.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if not all(
        np.isfinite(v) and v > 0
        for v in (scale, depth_factor, huber_delta, *source_scales.values())
    ):
        raise ValueError("expected positive finite scales")
    if (
        surface.ndim != 2
        or surface.shape[1] != 3
        or len(surface) < 4096
        or not np.isfinite(surface).all()
    ):
        raise ValueError("expected at least 4096 finite surface samples")
    origin = surface.mean(axis=0)
    cloud = (surface - origin) * scale / depth_factor
    span = float(np.ptp(cloud, axis=0).max())
    if span <= 1e-12:
        raise ValueError("degenerate surface")
    tree = cKDTree(cloud)
    result = {}
    for i in sorted(poses):
        initial = poses[i]
        frame = frames[i]
        source = np.asarray(source_cameras[i], dtype=float)
        if source.shape != (4, 4) or not np.allclose(source[3], [0, 0, 0, 1]):
            raise ValueError("expected a source camera transform")
        PoseState(source[:3, :3], source[:3, 3])
        view = dense._view(frame, initial, cloud, span)
        group = [Proposal(initial, 0.0, "base")]
        result[i] = group
        if view is None:
            continue
        points = np.asarray(frame.camera_points, dtype=float)
        valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
        held = points[valid][1024:2048]
        if len(held) < 256:
            continue
        cam = view.camera
        rot = cam[:3, :3]
        center = (
            rot.T
            @ (initial.translation + initial.rotation @ origin * scale - cam[:3, 3])
            / depth_factor
        )

        def loss(
            r: Points,
            c: Points,
            *,
            rot: Points = rot,
            held: Points = held,
            rim: Points = view.rim,
        ) -> float:
            local = rot.T @ r
            surface_camera = rotate_points(cloud[:4096], local) + c
            if surface_camera[:, 2].min() <= 0:
                return float("inf")
            distances = tree.query((held - c) @ local)[0]
            edges = np.abs(dense._rim(surface_camera) - rim) * c[2]
            return float(
                np.minimum(distances / span, 0.10).mean()
                + 0.6 * np.minimum(edges / span, 0.12).mean()
            )

        base = loss(initial.rotation, center)
        if not np.isfinite(base):
            continue
        group[0] = Proposal(initial, base, "base")
        seen = [initial.rotation]
        for h in sorted(frame.hypotheses, key=lambda q: q.candidate_index):
            try:
                candidate = robust_rigid_fit(
                    h.canonical_points,
                    h.scene_points,
                    h.weights,
                    source_scales[i],
                    huber_delta,
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            r = source[:3, :3].T @ candidate.rotation
            if any(
                np.trace((rot @ r).T @ v) > 1 + 2 * np.cos(np.deg2rad(8)) for v in seen
            ):
                continue
            alt = replace(view, rotation=r, rotated=rotate_points(cloud[:4096], r))
            fit = dense._fit(alt, cloud, tree, span, 1.0)
            if fit is None:
                continue
            rotation, xyz = fit
            seen.append(rotation)
            value = loss(rotation, xyz)
            if not np.isfinite(value) or value > 1.1 * base:
                continue
            shift = cam[:3, 3] + depth_factor * (rot @ xyz) - rotation @ origin * scale
            group.append(
                Proposal(
                    PoseState(rotation, shift),
                    value + 0.035 * base,
                    h.hypothesis_sha256,
                )
            )
    return result


def refine_trajectory(
    surface: Points,
    scale: float,
    poses: Mapping[int, PoseState],
    frames: Mapping[int, VisibleFrame],
    source_cameras: Mapping[int, Points],
    source_scales: Mapping[int, float],
    depth_factor: float,
    *,
    sequence_id: str,
    track_uid: str,
    huber_delta: float = 0.05,
) -> dict[int, Proposal]:
    """Select a consistent path on supported frames of one rigid track.

    Supply inputs keyed by the same non-negative frame indices. Each input
    pose needs at least one source hypothesis for its identity and timestamp.
    Omit frames with no pose. Motion costs use elapsed seconds across gaps.
    Source scales refer to the original scene of the sparse correspondences.
    Target poses use one shared scale. Multiply camera XYZ by depth_factor
    to convert to target units. No reference geometry enters this solve.
    """
    if not sequence_id or not track_uid:
        raise ValueError("expected a sequence and track identity")
    indices = sorted(poses)
    if (
        not poses.keys()
        == frames.keys()
        == source_cameras.keys()
        == source_scales.keys()
    ):
        raise ValueError("pose and camera keys must match")
    if not indices:
        return {}
    times = []
    for i in indices:
        hs = frames[i].hypotheses
        if not isinstance(i, (int, np.integer)) or i < 0 or not hs:
            raise ValueError("expected a supported non-negative frame index")
        if any(
            (h.sequence_id, h.track_uid, h.frame_index, h.frame_id, h.timestamp_seconds)
            != (sequence_id, track_uid, i, hs[0].frame_id, hs[0].timestamp_seconds)
            for h in hs
        ):
            raise ValueError("candidate identity or timestamp mismatch")
        times.append(hs[0].timestamp_seconds)
    options = _proposals(
        surface,
        scale,
        poses,
        frames,
        source_cameras,
        source_scales,
        depth_factor,
        huber_delta,
    )
    groups = [options[j] for j in indices]
    unary = [np.array([p.cost for p in group]) for group in groups]
    penalties = path_costs(
        groups,
        surface.mean(0) * scale,
        float(np.ptp(surface, axis=0).max() * scale),
        np.asarray(times),
    )
    picks = shortest(unary, penalties)
    return {j: options[j][k] for j, k in zip(indices, picks, strict=True)}
