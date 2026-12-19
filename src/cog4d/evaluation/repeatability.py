"""Temporal repeatability of frozen references, independent of model outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import EvaluationProtocol, SurfaceMetrics
from cog4d.contracts.evaluation import GroundTruthObject
from cog4d.evaluation.artifacts import read_point_cloud
from cog4d.evaluation.geometry import (
    apply_similarity,
    deterministic_point_sample,
    estimate_proper_similarity,
    stable_seed,
    surface_metrics,
)

Points = NDArray[np.float64]


def split_frames(indices: Sequence[int], held: int) -> tuple[list[int], list[int]]:
    """Take nine evenly spaced templates outside alternating ten-frame blocks."""
    if held not in (0, 1) or len(set(indices)) != len(indices):
        raise ValueError("Expected fold 0 or 1 and unique frame indices")
    train = sorted(i for i in indices if (i // 10) % 2 != held)
    test = sorted(i for i in indices if (i // 10) % 2 == held)
    if len(train) < 9 or not test:
        raise ValueError("Need nine training observations and a nonempty held fold")
    return [train[int((j + 0.5) * len(train) / 9)] for j in range(9)], test


def consensus(
    anchor: Points, neighbors: Sequence[Points], protocol: EvaluationProtocol, seed: int
) -> tuple[Points, int]:
    """Register neighbors to one frame and retain one median point per anchor."""
    try:
        from scipy.spatial import cKDTree  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("Reference repeatability requires SciPy") from exc

    samples = [anchor]
    failed = 0
    for points in neighbors:
        try:
            fit = estimate_proper_similarity(points, anchor, protocol, seed)
        except ValueError:
            failed += 1
            continue
        aligned = apply_similarity(points, fit.transform)
        samples.append(aligned[cKDTree(aligned).query(anchor)[1]])
    return np.asarray(np.median(np.stack(samples), axis=0), dtype=np.float64), failed


def _compare(
    points: Points, target: Points, protocol: EvaluationProtocol, seed: int
) -> tuple[SurfaceMetrics, bool]:
    try:
        transform = estimate_proper_similarity(points, target, protocol, seed).transform
    except ValueError:
        return SurfaceMetrics.zero(), True
    return surface_metrics(
        apply_similarity(points, transform),
        target,
        protocol.oa_threshold_m,
        protocol.nn_chunk_size,
    ), False


@dataclass(frozen=True)
class ReferenceFold:
    root: Path
    sequence_id: str
    obj: GroundTruthObject
    protocol: EvaluationProtocol
    held: int


def compare_fold(job: ReferenceFold) -> Mapping[str, object]:
    """Evaluate a single template and nine-frame consensus on disjoint times."""
    p = job.protocol
    frames = {o.frame_index: o for o in job.obj.observations}
    train, test = split_frames([o.frame_index for o in job.obj.observations], job.held)

    def seed(i: int, role: str) -> int:
        name = f"{job.sequence_id}:{job.obj.object_id}:{frames[i].frame_id}:{role}"
        return stable_seed(p.random_seed, name)

    def sample(i: int) -> Points:
        cloud = read_point_cloud(job.root, frames[i].point_cloud)
        return deterministic_point_sample(cloud, p.surface_sample_count, seed(i, "gt"))

    center = train[4]
    anchor = sample(center)
    merged, failures = consensus(
        anchor, [sample(i) for i in train if i != center], p, seed(center, "oa")
    )
    rows = []
    for i in test:
        target = sample(i)
        one, bad_one = _compare(anchor, target, p, seed(i, "oa"))
        many, bad_many = _compare(merged, target, p, seed(i, "oa"))
        rows.append(
            {
                "frame_id": frames[i].frame_id,
                "single": one.to_dict(),
                "consensus": many.to_dict(),
                "single_failed": bad_one,
                "consensus_failed": bad_many,
            }
        )
    return {
        "sequence_id": job.sequence_id,
        "object_id": job.obj.object_id,
        "held": job.held,
        "train": [frames[i].frame_id for i in train],
        "anchor_id": frames[center].frame_id,
        "neighbor_fit_failures": failures,
        "rows": rows,
    }
