"""Persist and verify accepted direct scene deformations."""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.artifacts import validate_mesh
from cog4d.contracts import CanonicalMeshRecord, FullRunManifest, GroundedTrack
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import canonical_json_bytes, validate_sha256
from cog4d.grounding.models import TrackGroundingSolution
from cog4d.grounding.shape_artifact import _mesh_record
from cog4d.io import (
    file_artifact,
    json_contract_artifact,
    load_json,
    safe_artifact_path,
)
from cog4d.io.mesh import read_ascii_mesh_ply, write_mesh_ply


def _frames(ids: Any, minimum: int) -> set[int]:
    if (
        not isinstance(ids, list)
        or len(ids) < minimum
        or any(type(i) is not int or i < 0 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("invalid scene evidence frames")
    return set(ids)


def _scores(values: Any, n: int) -> NDArray[np.float64]:
    if (
        not isinstance(values, list)
        or len(values) != n
        or any(type(x) not in (float, int) for x in values)
    ):
        raise ValueError("invalid scene evidence scores")
    scores = np.asarray(values, dtype=np.float64)
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("invalid scene evidence scores")
    return scores


def _check_evidence(method: str, evidence: dict[str, Any], allowed: set[int]) -> None:
    if not isinstance(evidence, dict):
        raise ValueError("missing scene evidence")
    if method == "handle" and set(evidence) == {"train", "held", "held_errors"}:
        # Vessel fitting precedes matching and splits source views in 10-frame blocks.
        train = _frames(evidence["train"], 16)
        held = _frames(evidence["held"], 8)
        original, baseline, final = _scores(evidence["held_errors"], 3)
        if (
            all(i // 10 % 3 != 1 for i in train)
            and all(i // 10 % 3 == 1 for i in held)
            and final < original
            and final <= baseline
        ):
            return
    if method == "box" and set(evidence) == {"before", "after", "held"}:
        ids = _frames(evidence["held"], 6)
        before = _scores(evidence["before"], len(ids))
        after = _scores(evidence["after"], len(ids))
        gain = after - before
        threshold = 0.002 + np.finfo(float).eps
        if (
            ids <= allowed
            and np.all(before <= 1)
            and np.all(after <= 1)
            and np.mean(gain) > threshold
            and np.median(gain) > threshold
        ):
            return
    raise ValueError("invalid direct scene fit evidence")


def _read_mesh(
    root: Path, mesh: CanonicalMeshRecord
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.uint8]]:
    from cog4d.visualization.artifacts import ArtifactLoader

    loader = ArtifactLoader(root)
    loader.path(mesh.metadata_artifact)
    points, faces, colors = read_ascii_mesh_ply(loader.path(mesh.artifact))
    validate_mesh(points, faces, min_vertices=3, min_faces=1)
    if (
        len(points) != mesh.vertex_count
        or len(faces) != mesh.face_count
        or mesh != _mesh_record(mesh, points)
        or mesh.artifact.media_type != "model/ply"
        or mesh.metadata_artifact.media_type != "application/json"
    ):
        raise ValueError("scene geometry does not match mesh record")
    if colors is None:
        colors = np.full(points.shape, 180, dtype=np.uint8)
    return points, faces, colors


def _report(
    source: CanonicalMeshRecord,
    track: TrackGroundingSolution | GroundedTrack,
    grounding_hash: str,
    output: str,
    method: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "method": method,
        "sequence": track.sequence_id,
        "track": track.track_uid,
        "source": source.to_dict(),
        "output": output,
        "scale": float(track.shared_scale),
        "grounding_hash": grounding_hash,
        "reason": "accepted",
        "evidence": evidence,
    }


def persist_scene_mesh(
    root: Path,
    source: CanonicalMeshRecord,
    solution: TrackGroundingSolution,
    vertices: NDArray[np.float64],
    grounding_hash: str,
    *,
    method: str,
    evidence: dict[str, Any],
) -> CanonicalMeshRecord:
    """Write only the grounded replacement, preserving completion artifacts."""
    validate_path_component(solution.track_uid, "track_uid")
    validate_sha256(grounding_hash)
    _check_evidence(method, evidence, {o.frame_index for o in solution.observations})
    folder = f"grounding/{solution.track_uid}"
    dst = safe_artifact_path(root, f"{folder}/refined.ply")
    metadata_path = f"{folder}/scene_fit.json"
    if (
        solution.scale_mode != "shared"
        or source.artifact.path == f"{folder}/refined.ply"
        or source.metadata_artifact.path == metadata_path
    ):
        raise ValueError("unexpected scene mesh replacement")
    original, faces, colors = _read_mesh(root, source)
    points, _ = validate_mesh(vertices, faces, min_vertices=3, min_faces=1)
    if points.shape != original.shape or np.array_equal(points, original):
        raise ValueError("invalid scene vertex update")
    write_mesh_ply(dst, points, faces, colors)
    artifact = file_artifact(root, dst, media_type="model/ply")
    report = _report(
        source, solution, grounding_hash, artifact.sha256, method, evidence
    )
    metadata = json_contract_artifact(root, metadata_path, report)
    return _mesh_record(source, points, artifact=artifact, metadata_artifact=metadata)


def validate_scene_mesh(
    root: Path, source: CanonicalMeshRecord, track: GroundedTrack, full: FullRunManifest
) -> None:
    """Check linked geometry, provenance and the recorded acceptance statistics."""
    from cog4d.visualization.artifacts import ArtifactLoader

    mesh = track.canonical_mesh
    folder = f"grounding/{track.track_uid}"
    if (
        track.scale_mode != "shared"
        or track.sequence_id != full.sequence_id
        or track.grounding_config_hash != full.grounding_config_hash
        or mesh.artifact.path != f"{folder}/refined.ply"
        or mesh.metadata_artifact.path != f"{folder}/scene_fit.json"
    ):
        raise ValueError("unexpected scene mesh replacement")
    report = load_json(ArtifactLoader(root).path(mesh.metadata_artifact))
    method, evidence = report.get("method"), report.get("evidence")
    if not isinstance(method, str) or not isinstance(evidence, dict):
        raise ValueError("missing scene fit provenance")
    _check_evidence(
        method, evidence, {o.frame_index for o in track.trajectory.observations}
    )
    expected = _report(
        source,
        track,
        full.grounding_config_hash,
        mesh.artifact.sha256,
        method,
        evidence,
    )
    if canonical_json_bytes(report) != canonical_json_bytes(expected):
        raise ValueError("invalid scene fit provenance")
    original, faces, colors = _read_mesh(root, source)
    points, triangles, rgb = _read_mesh(root, mesh)
    if (
        mesh
        != _mesh_record(
            source,
            points,
            artifact=mesh.artifact,
            metadata_artifact=mesh.metadata_artifact,
        )
        or np.array_equal(original, points)
        or not np.array_equal(faces, triangles)
        or not np.array_equal(colors, rgb)
    ):
        raise ValueError("invalid scene mesh deformation")
