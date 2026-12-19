"""Compare proposal meshes against a grounded anchor on held-out input frames."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cog4d.completion.consensus import Points, ShapeChoice
from cog4d.completion.projected import select_projected_shape
from cog4d.completion.registration import align_completions
from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.grounding.models import PoseState
from cog4d.grounding.surface_refinement import Observation, refine_surface
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.io.artifacts import safe_artifact_path, sha256_file
from cog4d.io.mesh import read_ascii_mesh_ply, write_mesh_ply


@dataclass(frozen=True)
class SelectedMesh:
    """A path provides the topology and colors. Replacements are in anchor space."""

    choice: ShapeChoice
    source: Path
    vertices: Points | None

    def write(self, path: Path) -> None:
        if path.exists():
            raise FileExistsError(path)
        v, faces, colors = read_ascii_mesh_ply(self.source)
        write_mesh_ply(
            path, v if self.vertices is None else self.vertices, faces, colors
        )


def _proposal_paths(
    root: Path, sequence_id: str, track_uid: str
) -> tuple[set[int], dict[str, Path]]:
    plan = json.loads((root / "plan.json").read_bytes())
    meshes = json.loads((root / "meshes.json").read_bytes())
    if plan["sequence_id"] != sequence_id or meshes["sequence_id"] != sequence_id:
        raise ValueError("Proposal sequence does not match the grounded track")
    tracks = [t for t in plan["tracks"] if t["track_uid"] == track_uid]
    if len(tracks) != 1:
        raise ValueError("Expected one proposal plan for this track")
    track = tracks[0]
    index: dict[tuple[int, int], Path] = {}
    for row in meshes["meshes"]:
        if row["track_uid"] != track_uid:
            continue
        key = (row["frame_index"], row["seed"])
        if key in index:
            raise ValueError("Duplicate proposal mesh")
        path = safe_artifact_path(root, row["mesh"])
        if sha256_file(path) != row["sha256"]:
            raise ValueError("Proposal mesh hash mismatch")
        index[key] = path
    paths: dict[str, Path] = {}
    excluded: set[int] = set()
    # Quartile proposals belong to an earlier step and are not alternatives here.
    for job in track["proposals"]:
        frame, seed = job["reference"]["frame_index"], job["seed"]
        if frame not in (track["baseline"], track["stable"]):
            raise ValueError("Unexpected completion frame")
        name = ("base" if frame == track["baseline"] else "alternate") + str(seed)
        if name in paths or (frame, seed) not in index:
            raise ValueError("Expected one mesh per planned frame and seed")
        paths[name] = index[frame, seed]
        excluded.add(frame)
    if not paths:
        raise ValueError("No proposals for this track")
    return excluded, paths


def _split_views(
    poses: Mapping[int, PoseState],
    observations: Mapping[int, VisibleFrame],
    excluded: set[int],
) -> tuple[list[Observation], dict[int, VisibleFrame]]:
    """Keep one ten-frame block in three for comparison. Never fit on these frames."""
    training: list[Observation] = []
    validation: dict[int, VisibleFrame] = {}
    for i in sorted((poses.keys() & observations.keys()) - excluded):
        frame, pose = observations[i], poses[i]
        transform = np.asarray(frame.world_from_camera)
        if i < 0 or transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Invalid frame index or camera transform")
        if i // 10 % 3 == 1:
            validation[i] = frame
        else:
            axes = transform[:3, :3]
            training.append(
                (
                    len(training),
                    frame.camera_points,
                    axes.T @ pose.rotation,
                    (pose.translation - transform[:3, 3]) @ axes,
                )
            )
    return training, validation


def select_proposal_mesh(
    root: Path,
    *,
    sequence_id: str,
    track_uid: str,
    anchor: Path,
    scale: float,
    poses: Mapping[int, PoseState],
    observations: Mapping[int, VisibleFrame],
    seed: int = 0,
) -> SelectedMesh:
    """Compare candidates at shared scale and fixed poses, without evaluation data.

    Supply the track's current canonical mesh, object-to-world poses and visible
    camera-space points in scene units. Missing views are skipped. Keep the
    anchor unless another mesh wins on the held-out views.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite shared scale")
    excluded, paths = _proposal_paths(root, sequence_id, track_uid)
    training, validation = _split_views(poses, observations, excluded)
    sampling_seed = stable_seed(seed, track_uid + ":candidate")
    v, f, _ = read_ascii_mesh_ply(anchor)
    base = sample_mesh_surface(v, f, 32768, sampling_seed)
    surfaces = {"anchor": base * scale}
    replacements: dict[str, Points] = {}
    for name, path in paths.items():
        vertices, faces, _ = read_ascii_mesh_ply(path)
        samples = sample_mesh_surface(vertices, faces, 32768, sampling_seed)
        alignment = align_completions(samples, base)
        if alignment.error > 0.18:
            continue
        aligned = alignment.apply(vertices.astype(float))
        fit = refine_surface(aligned, alignment.apply(samples), scale, training)
        if fit is not None and fit.vertices is not None:
            aligned = fit.vertices
        surfaces[name] = (
            sample_mesh_surface(aligned, faces, 32768, sampling_seed) * scale
        )
        replacements[name] = aligned
    choice = select_projected_shape(surfaces, poses, validation, anchor="anchor")
    return SelectedMesh(
        choice, paths.get(choice.selected, anchor), replacements.get(choice.selected)
    )
