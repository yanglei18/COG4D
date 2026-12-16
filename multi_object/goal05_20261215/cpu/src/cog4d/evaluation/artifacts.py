"""Self-contained evaluation artifact readers, writers, and validators."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import (
    ArrayArtifact,
    EvaluationGroundTruthManifest,
    EvaluationResults,
    PointCloudArtifact,
)
from cog4d.io import safe_artifact_path
from cog4d.io.artifacts import load_npy, sha256_file
from cog4d.io.mesh import read_ascii_ply_vertices


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with source.open("rb") as source_handle, temporary.open("wb") as target_handle:
        for chunk in iter(lambda: source_handle.read(1024 * 1024), b""):
            target_handle.write(chunk)
        target_handle.flush()
        os.fsync(target_handle.fileno())
    temporary.replace(destination)


def read_point_cloud(root: Path, artifact: PointCloudArtifact) -> NDArray[np.float32]:
    path = safe_artifact_path(root, artifact.path)
    if not path.is_file() or sha256_file(path) != artifact.sha256:
        raise ValueError(
            f"GT point-cloud artifact is missing or changed: {artifact.path}"
        )
    points, _ = read_ascii_ply_vertices(path)
    if len(points) != artifact.point_count or len(points) < 3:
        raise ValueError(f"GT point-cloud count mismatch: {artifact.path}")
    return points


def validate_gt_artifacts(
    manifest: EvaluationGroundTruthManifest,
    root: Path,
) -> None:
    for sequence in manifest.sequences:
        read_point_cloud(root, sequence.static_anchor)
        if sequence.static_alignment_pairs is not None:
            read_point_cloud(root, sequence.static_alignment_pairs.prediction_points)
            read_point_cloud(root, sequence.static_alignment_pairs.reference_points)
        for obj in sequence.objects:
            for observation in obj.observations:
                read_point_cloud(root, observation.point_cloud)


def metric_artifacts(results: EvaluationResults) -> tuple[ArrayArtifact, ...]:
    artifacts: list[ArrayArtifact] = []
    for alignment in results.sequence_alignments:
        artifacts.extend(
            (alignment.prediction_static_points, alignment.reference_static_points)
        )
    for observation in results.observations:
        artifacts.append(observation.reference_points)
        if observation.prediction_points is not None:
            artifacts.append(observation.prediction_points)
    return tuple(artifacts)


def validate_metric_artifacts(
    root: Path, artifacts: tuple[ArrayArtifact, ...]
) -> tuple[int, list[str]]:
    errors: list[str] = []
    declared: dict[str, ArrayArtifact] = {}
    for artifact in artifacts:
        previous = declared.get(artifact.path)
        if previous is not None:
            if previous != artifact:
                errors.append(f"conflicting metric artifact: {artifact.path}")
            continue
        declared[artifact.path] = artifact
        try:
            path = safe_artifact_path(root, artifact.path)
        except ValueError as error:
            errors.append(str(error))
            continue
        if not path.is_file():
            errors.append(f"missing metric artifact: {artifact.path}")
            continue
        if sha256_file(path) != artifact.sha256:
            errors.append(f"metric artifact hash mismatch: {artifact.path}")
            continue
        try:
            array = load_npy(path)
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"invalid metric artifact {artifact.path}: {error}")
            continue
        if tuple(int(item) for item in array.shape) != artifact.shape:
            errors.append(f"metric array shape mismatch: {artifact.path}")
        if np.dtype(array.dtype) != np.dtype(artifact.dtype):
            errors.append(f"metric array dtype mismatch: {artifact.path}")
        if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
            errors.append(
                f"metric array must be finite floating point: {artifact.path}"
            )
    return len(declared), errors


def load_metric_points(root: Path, artifact: ArrayArtifact) -> NDArray[np.float64]:
    points = np.asarray(
        load_npy(safe_artifact_path(root, artifact.path)), dtype=np.float64
    )
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 1:
        raise ValueError(f"metric points must have shape [N, 3]: {artifact.path}")
    if not np.isfinite(points).all():
        raise ValueError(f"metric points must be finite: {artifact.path}")
    return points
