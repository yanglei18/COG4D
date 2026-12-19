"""Persist and verify an opt-in shape update without mutating completion artifacts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from cog4d.completion.axis_refinement import AxisParams, deform
from cog4d.contracts import CanonicalMeshRecord, FullRunManifest, GroundedTrack
from cog4d.grounding.axis_postfit import refine_canonical_mesh
from cog4d.grounding.models import TrackGroundingSolution
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.io import (
    file_artifact,
    json_contract_artifact,
    load_json,
    safe_artifact_path,
)
from cog4d.io.mesh import read_ascii_mesh_ply, write_mesh_ply


def _mesh_record(
    source: CanonicalMeshRecord, vertices: np.ndarray, **links: Any
) -> CanonicalMeshRecord:
    v = vertices.astype(np.float32)
    return replace(
        source,
        bounds_min=tuple(v.min(axis=0).tolist()),
        bounds_max=tuple(v.max(axis=0).tolist()),
        **links,
    )


def fit_shape_artifact(
    root: Path,
    source: CanonicalMeshRecord,
    solution: TrackGroundingSolution,
    frames: dict[int, VisibleFrame],
    seed: int,
    grounding_hash: str,
) -> CanonicalMeshRecord:
    from cog4d.visualization.artifacts import ArtifactLoader

    path = ArtifactLoader(root).path(source.artifact)
    v, faces, colors = read_ascii_mesh_ply(path)
    vertices, fit = refine_canonical_mesh(v, faces, solution, frames, seed=seed)
    folder = f"grounding/{solution.track_uid}"
    report = {
        "method": "canonical_axis_postfit_v1",
        "sequence": solution.sequence_id,
        "track": solution.track_uid,
        "source": source.to_dict(),
        "scale": solution.shared_scale,
        "seed": seed,
        "grounding_hash": grounding_hash,
        "reason": fit.reason,
        "train": list(fit.train),
        "valid": list(fit.valid),
        "before": fit.before,
        "after": fit.after,
        "wins": fit.wins,
    }
    if not fit.accepted:
        json_contract_artifact(root, f"{folder}/axis_fit.json", report)
        return source
    if fit.params is None:
        raise ValueError("accepted shape fit missing parameters")
    dst = safe_artifact_path(root, f"{folder}/refined.ply")
    write_mesh_ply(dst, vertices, faces, colors)
    artifact = file_artifact(root, dst, media_type="model/ply")
    p = fit.params
    report.update(
        output=artifact.sha256,
        axes=p.axes.tolist(),
        center=p.center.tolist(),
        delta=p.delta.tolist(),
        size=float(p.size),
    )
    metadata = json_contract_artifact(root, f"{folder}/axis_fit.json", report)
    return _mesh_record(source, vertices, artifact=artifact, metadata_artifact=metadata)


def validate_shape_link(
    root: Path, source: CanonicalMeshRecord, track: GroundedTrack, full: FullRunManifest
) -> None:
    """Reconstruct the changed mesh from its source and declared fit."""
    from cog4d.runtime.grounding_outcome_verify import read_grounding_config
    from cog4d.visualization.artifacts import ArtifactLoader

    mesh = track.canonical_mesh
    if mesh == source:
        return
    loader = ArtifactLoader(root)
    config = read_grounding_config(
        load_json(loader.path(full.grounding_manifest)), full.grounding_config_hash
    )
    if config is not None and config.refines_scene:
        from cog4d.grounding.scene_mesh import validate_scene_mesh

        validate_scene_mesh(root, source, track, full)
        return
    folder = f"grounding/{track.track_uid}"
    if (
        config is None
        or not config.refines_canonical_axes
        or track.scale_mode != "shared"
        or mesh.artifact.path != f"{folder}/refined.ply"
        or mesh.metadata_artifact.path != f"{folder}/axis_fit.json"
        or mesh.artifact.media_type != "model/ply"
        or mesh.metadata_artifact.media_type != "application/json"
    ):
        raise ValueError("unexpected canonical mesh replacement")
    report = load_json(loader.path(mesh.metadata_artifact))
    expected = {
        "method": "canonical_axis_postfit_v1",
        "sequence": track.sequence_id,
        "track": track.track_uid,
        "source": source.to_dict(),
        "output": mesh.artifact.sha256,
        "grounding_hash": full.grounding_config_hash,
        "scale": track.shared_scale,
        "reason": "accepted",
    }
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("invalid canonical axis fit provenance")
    _check_acceptance(report, track)
    p = AxisParams(
        np.asarray(report.get("axes"), dtype=float),
        np.asarray(report.get("center"), dtype=float),
        float(report.get("size", 0)),
        np.asarray(report.get("delta"), dtype=float),
    )
    if (
        p.axes.shape != (3, 3)
        or p.center.shape != (3,)
        or p.delta.shape != (6,)
        or not all(np.isfinite(v).all() for v in p)
        or not np.allclose(p.axes.T @ p.axes, np.eye(3), rtol=0, atol=1e-8)
        or p.size <= 0
        or np.any(p.delta[:3] < -0.25)
        or np.any(p.delta[:3] > 0.35)
        or np.any(abs(p.delta[3:]) > 0.22)
    ):
        raise ValueError("invalid canonical axis parameters")
    v, faces, colors = read_ascii_mesh_ply(loader.path(source.artifact))
    x, triangles, rgb = read_ascii_mesh_ply(loader.path(mesh.artifact))
    if colors is None:
        colors = np.full(v.shape, 180, dtype=np.uint8)
    target = deform(v.astype(float) * track.shared_scale, p) / track.shared_scale
    if (
        mesh
        != _mesh_record(
            source, x, artifact=mesh.artifact, metadata_artifact=mesh.metadata_artifact
        )
        or len(v) != source.vertex_count
        or len(faces) != source.face_count
        or not np.array_equal(x, target.astype(np.float32))
        or not np.array_equal(faces, triangles)
        or rgb is None
        or not np.array_equal(colors, rgb)
    ):
        raise ValueError("canonical axis fit does not reproduce the grounded mesh")


def _check_acceptance(report: dict[str, Any], track: GroundedTrack) -> None:
    allowed = {o.frame_index for o in track.trajectory.observations}
    for block, key in enumerate(("train", "valid")):
        ids = report.get(key)
        if (
            not isinstance(ids, list)
            or len(ids) < 10
            or any(
                type(i) is not int or i not in allowed or i // 10 % 2 != block
                for i in ids
            )
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("invalid canonical axis fit evidence frames")
    before, after, wins = (report.get(k) for k in ("before", "after", "wins"))
    n = len(report["valid"])
    if (
        not isinstance(before, float)
        or not isinstance(after, float)
        or not np.isfinite([before, after]).all()
        or not 0 <= after < 0.95 * before
        or type(wins) is not int
        or wins > n
        or 3 * wins < 2 * n
    ):
        raise ValueError("canonical axis fit did not pass validation")
