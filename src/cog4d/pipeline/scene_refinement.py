"""Close the single-video scene solver over verified in-run artifacts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cog4d.config import config_hash
from cog4d.contracts import CanonicalObjectRecord, GeometryManifest
from cog4d.contracts.tracks import ObjectTrackRecord
from cog4d.full_config import FullCog4DConfig, GroundingConfig
from cog4d.grounding.models import HypothesisData, TrackGroundingSolution
from cog4d.grounding.optimizer import _observation_solution
from cog4d.grounding.scene_mesh import persist_scene_mesh
from cog4d.grounding.trajectory_preparation import prepare_solved_trajectory
from cog4d.grounding.trajectory_scene import (
    TrajectorySolution,
    refine_scene_trajectories,
)
from cog4d.io.artifacts import atomic_write_json
from cog4d.io.mesh import read_ascii_mesh_ply
from cog4d.pipeline.trajectory_inputs import build_matched_track
from cog4d.visualization.artifacts import ArtifactLoader

if TYPE_CHECKING:
    from cog4d.pipeline.scene_shapes import SceneShapes

Solved = tuple[CanonicalObjectRecord, TrackGroundingSolution]


def _update_poses(
    sparse: TrackGroundingSolution,
    refined: TrajectorySolution,
    hypotheses: tuple[HypothesisData, ...],
    config: GroundingConfig,
    *,
    shape_changed: bool,
) -> TrackGroundingSolution:
    """Keep gaps and refresh support statistics against the selected sparse pairs."""
    poses = refined.smooth(shape_changed=shape_changed)
    if set(poses) != {o.frame_index for o in sparse.observations}:
        raise ValueError("scene refinement changed the supported observation set")
    by_key = {(h.frame_index, h.hypothesis_sha256): h for h in hypotheses}
    scale = refined.rigid.shared_scale
    observations = []
    for old in sparse.observations:
        i = old.frame_index
        src = refined.path[i].source
        digest = old.hypothesis_sha256 if src == "base" else src
        h = by_key.get((i, digest))
        if (
            h is None
            or h.track_uid != sparse.track_uid
            or h.sequence_id != sparse.sequence_id
        ):
            raise ValueError("trajectory references an unknown matching hypothesis")
        observations.append(_observation_solution(h, scale, poses[i], config))
    return replace(sparse, shared_scale=scale, observations=tuple(observations))


def refine_solutions(
    root: Path,
    geometry: GeometryManifest,
    tracks: dict[int, ObjectTrackRecord],
    eligible: dict[int, tuple[HypothesisData, ...]],
    solved: list[Solved],
    config: FullCog4DConfig,
    shapes: SceneShapes,
    matching_meshes: dict[str, str],
) -> list[Solved]:
    """Fit all supported tracks together in the input pointmap coordinate system."""
    seed = config.foundation.pipeline.random_seed
    loader = ArtifactLoader(root)
    inputs = {}
    for item, sparse in solved:
        uid = item.track_uid
        if item.mesh is None or matching_meshes.get(uid) != item.mesh.artifact.sha256:
            raise ValueError(
                "scene solver requires correspondences from the matching mesh"
            )
        batch, rays = build_matched_track(
            root,
            geometry,
            tracks[item.track_id],
            item.mesh,
            eligible[item.track_id],
            sparse.shared_scale,
            seed=seed,
        )
        vertices, faces, _ = read_ascii_mesh_ply(loader.path(item.mesh.artifact))
        # In a native single-camera run there is no cross-reconstruction scale transfer.
        inputs[uid] = prepare_solved_trajectory(
            vertices.astype(float),
            faces,
            batch.source_frames,
            batch.target_frames,
            sparse,
            fallback_ratio=1.0,
            depth_factor=1.0,
            seed=seed,
            rays=rays,
        )
    refined = refine_scene_trajectories(geometry.sequence_id, inputs, seed=seed)
    results = []
    reports: dict[str, dict[str, Any]] = {}
    for item, sparse in solved:
        uid = item.track_uid
        assert item.mesh is not None
        fit = refined[uid]
        vessel = shapes.vessels.get(uid)
        correction = None
        method = "unchanged"
        if vessel is not None and vessel.shape_changed:
            assert vessel.handle is not None
            method = "handle"
            correction = (
                vessel.final_vertices,
                {
                    "train": list(vessel.shell.train),
                    "held": list(vessel.shell.held),
                    "held_errors": list(vessel.handle.held_errors),
                },
            )
        elif vessel is None and uid in shapes.excluded:
            from cog4d.pipeline.shape_inputs import refine_box

            correction = refine_box(
                root,
                geometry,
                tracks[item.track_id],
                item.mesh,
                fit,
                root / "proposals",
                shapes.excluded[uid],
                seed=seed,
            )
            if correction is not None:
                method = "box"
        updated = _update_poses(
            sparse,
            fit,
            eligible[item.track_id],
            config.grounding,
            shape_changed=correction is not None,
        )
        mesh = item.mesh
        if correction is not None:
            points, evidence = correction
            mesh = persist_scene_mesh(
                root,
                mesh,
                updated,
                points,
                config_hash(config.grounding),
                method=method,
                evidence=evidence,
            )
        reports[uid] = {
            "matching_mesh_sha256": item.mesh.artifact.sha256,
            "output_mesh_sha256": mesh.artifact.sha256,
            "post_match_shape": method,
            "supported_frames": len(updated.observations),
            "changed_hypotheses": sum(
                a.hypothesis_sha256 != b.hypothesis_sha256
                for a, b in zip(sparse.observations, updated.observations, strict=True)
            ),
            "initial_scale": sparse.shared_scale,
            "final_scale": updated.shared_scale,
        }
        results.append((replace(item, mesh=mesh), updated))
    atomic_write_json(
        root / "diagnostics/scene_refinement.json",
        {
            "sequence_id": geometry.sequence_id,
            "tracks": reports,
        },
    )
    return results
