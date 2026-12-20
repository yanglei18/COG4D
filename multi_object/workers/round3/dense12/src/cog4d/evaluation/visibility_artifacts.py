"""Persist and replay the optional GT-supported evaluation without altering GT."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

from cog4d.contracts import EvaluationProtocol, FileArtifact, SurfaceMetrics
from cog4d.evaluation.geometry import apply_similarity, surface_metrics
from cog4d.io import file_artifact, safe_artifact_path
from cog4d.io.artifacts import atomic_write_json, load_json, sha256_file


def checked_file(root: Path, descriptor: dict[str, Any]) -> Path:
    artifact = FileArtifact.from_dict(descriptor)
    path = safe_artifact_path(root, artifact.path)
    if sha256_file(path) != artifact.sha256:
        raise ValueError(f"visibility artifact hash mismatch: {artifact.path}")
    if artifact.byte_count is not None and path.stat().st_size != artifact.byte_count:
        raise ValueError(f"visibility artifact size mismatch: {artifact.path}")
    return path


def bind_support(support: dict[str, Any], gt: Any) -> None:
    """Bind geometry, not prediction-specific association manifest bytes."""
    if len(gt.sequences) != 1:
        raise ValueError("GT support v1 requires one sequence per evaluation")
    sequence = gt.sequences[0]
    if support["sequence_id"] != sequence.sequence_id:
        raise ValueError("visibility support sequence differs from GT")
    hashes = {item["sha256"] for item in support["geometry_bindings"]}
    expected = {sequence.static_anchor.sha256}
    identities = set()
    for obj in sequence.objects:
        if obj.object_id not in support["object_labels"]:
            raise ValueError("visibility support lacks GT object")
        for observation in obj.observations:
            expected.add(observation.point_cloud.sha256)
            identities.add((observation.frame_index, observation.frame_id))
    if not expected <= hashes:
        raise ValueError("visibility support geometry differs from frozen GT")
    actual = {(v["frame_index"], v["frame_id"]) for v in support["views"]}
    if identities != actual:
        raise ValueError("visibility support frame identities differ from GT")


def copy_support(
    path: Path, gt: Any, output: Path
) -> tuple[dict[str, Any], FileArtifact]:
    from cog4d.evaluation.support import load_support

    support = load_support(path)
    bind_support(support, gt)
    destination = output / "inputs" / "visibility_support"
    shutil.copytree(support["_root"], destination)
    copied = load_support(destination / "support_manifest.json")
    bind_support(copied, gt)
    return copied, file_artifact(
        output, destination / "support_manifest.json", media_type="application/json"
    )


def supported_scores(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    reference: np.ndarray,
    oa_transform: Any,
    sg_transform: Any,
    protocol: EvaluationProtocol,
    support: dict[str, Any],
    frame_index: int,
    object_id: str,
) -> dict[str, Any]:
    from cog4d.evaluation.support import load_views
    from cog4d.evaluation.visibility import classify_visibility

    cache = support.setdefault("_view_cache", {})
    if frame_index not in cache:
        cache[frame_index] = load_views(support, frame_index)
    views = cache[frame_index]
    parameters = support["parameters"]
    result: dict[str, Any] = {"camera_ids": [v["camera_id"] for v in views]}
    for metric, transform, threshold in (
        ("oa", oa_transform, protocol.oa_threshold_m),
        ("sg", sg_transform, protocol.sg_threshold_m),
    ):
        aligned = apply_similarity(points, transform)
        visibility = classify_visibility(
            apply_similarity(vertices, transform),
            faces,
            aligned,
            views,
            int(support["object_labels"][object_id]),
            occlusion_tolerance_m=parameters["occlusion_tolerance_m"],
            self_tolerance_m=parameters["self_tolerance_m"],
            ray_radius_pixels=parameters["ray_radius_pixels"],
        )
        kept = aligned[visibility.keep]
        result[metric] = {
            "visibility": visibility,
            "score": surface_metrics(kept, reference, threshold, protocol.nn_chunk_size)
            if len(kept)
            else SurfaceMetrics.zero(),
            "unfiltered": surface_metrics(
                aligned, reference, threshold, protocol.nn_chunk_size
            ),
        }
    return result


def persist_visibility(
    output: Path,
    prefix: str,
    canonical_mesh: FileArtifact,
    computed: dict[str, Any],
    support_sha256: str,
) -> FileArtifact:
    report: dict[str, Any] = {
        "schema_version": "cog4d_visibility_observation_v1",
        "support_sha256": support_sha256,
        "canonical_mesh": canonical_mesh.to_dict(),
        "camera_ids": computed["camera_ids"],
    }
    for metric in ("oa", "sg"):
        entry = computed[metric]
        visibility = entry["visibility"]
        path = output / prefix / f"{metric}_visibility.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            np.savez_compressed(
                handle, keep=visibility.keep, reasons=visibility.reasons
            )
        report[metric] = {
            "mask": file_artifact(
                output, path, media_type="application/x-npz"
            ).to_dict(),
            "stats": visibility.stats,
            "unfiltered": entry["unfiltered"].to_dict(),
        }
    report_path = output / prefix / "visibility.json"
    atomic_write_json(report_path, report)
    return file_artifact(output, report_path, media_type="application/json")


def compare_visibility(
    output: Path,
    descriptor: FileArtifact,
    computed: dict[str, Any],
    support_sha256: str,
) -> dict[str, Any]:
    report = load_json(checked_file(output, descriptor.to_dict()))
    if report.get("schema_version") != "cog4d_visibility_observation_v1":
        raise ValueError("invalid visibility observation schema")
    if report.get("support_sha256") != support_sha256:
        raise ValueError("visibility observation references different support")
    if report["camera_ids"] != computed["camera_ids"]:
        raise ValueError("visibility camera identities differ")
    for metric in ("oa", "sg"):
        path = checked_file(output, report[metric]["mask"])
        visibility = computed[metric]["visibility"]
        with np.load(path, allow_pickle=False) as arrays:
            if not np.array_equal(
                arrays["keep"], visibility.keep
            ) or not np.array_equal(arrays["reasons"], visibility.reasons):
                raise ValueError(f"stored {metric} visibility mask differs")
        if report[metric]["stats"] != visibility.stats:
            raise ValueError(f"stored {metric} visibility statistics differ")
        if report[metric]["unfiltered"] != computed[metric]["unfiltered"].to_dict():
            raise ValueError(f"stored unfiltered {metric} differs")
    return report
