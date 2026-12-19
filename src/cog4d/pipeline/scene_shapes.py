"""Select and correct canonical meshes before the final correspondence pass."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.artifacts import validate_mesh
from cog4d.completion.handle_correction import HandledVessel, correct_handled_vessel
from cog4d.completion.planning import Foundation, TrackPlan, plan_completion
from cog4d.completion.selection import select_proposal_mesh
from cog4d.completion.vessel_correction import VesselObservation, observe_vessel
from cog4d.config import config_hash
from cog4d.contracts import (
    CanonicalMeshRecord,
    CompletionManifest,
    ObjectTrackRecord,
    ObservationStatus,
)
from cog4d.evaluation.geometry import stable_seed
from cog4d.full_config import FullCog4DConfig
from cog4d.grounding import solve_track_grounding
from cog4d.grounding.models import TrackGroundingSolution
from cog4d.grounding.trajectory_scene import mask_contour_rays
from cog4d.io import file_artifact, json_contract_artifact, load_json
from cog4d.io.artifacts import atomic_write_json
from cog4d.io.mesh import read_ascii_mesh_ply, write_mesh_ply
from cog4d.pipeline.correspondence_stage import CorrespondenceStageResult
from cog4d.pipeline.grounding_stage import _preflight_grounding_support
from cog4d.pipeline.outline_inputs import _rgb, correct_box_outline
from cog4d.pipeline.trajectory_inputs import build_matched_track, inverse_intrinsics
from cog4d.runtime.completion_proposals import generate_meshes

Points = NDArray[np.float64]


@dataclass
class SceneShapes:
    excluded: dict[str, set[int]] = field(default_factory=dict)
    vessels: dict[str, HandledVessel] = field(default_factory=dict)


def _generate(
    run: Foundation, config: FullCog4DConfig, plans: tuple[TrackPlan, ...], output: Path
) -> None:
    output.mkdir(exist_ok=False)
    selected = {p.track_uid for p in plans}
    atomic_write_json(
        output / "plan.json",
        {
            "sequence_id": run.sequence.sequence_id,
            "tracks": [asdict(p) for p in plans],
            "excluded_tracks": [
                {
                    "track_uid": t.track_uid,
                    "reason": t.reason_code or "insufficient_support",
                }
                for t in run.tracks.tracks
                if t.track_uid not in selected
            ],
        },
    )
    rows = list(generate_meshes(run, plans, config.foundation, output))
    if len(rows) != sum(len(p.proposals) for p in plans):
        raise RuntimeError("Incomplete proposal set")
    atomic_write_json(
        output / "meshes.json",
        {
            "sequence_id": run.sequence.sequence_id,
            "config_hash": config_hash(config.foundation),
            "meshes": rows,
        },
    )


def _views(
    run: Foundation,
    track: ObjectTrackRecord,
    excluded: set[int],
    rays: dict[int, Points],
) -> Iterator[VesselObservation]:
    for obs in track.observations:
        i = obs.frame_index
        if (
            i in excluded
            or obs.status != ObservationStatus.ACCEPTED
            or obs.touches_border
            or obs.owned_mask is None
        ):
            continue
        cam = run.geometry.frames[i]
        mask = run.loader.array(obs.owned_mask)
        if mask.dtype != np.bool_ or mask.shape != cam.local_raw.shape[:2]:
            raise ValueError("invalid vessel mask")
        matrix = inverse_intrinsics(run.loader.array(cam.local_raw))
        if matrix is None:
            continue
        owned = mask.astype(bool, copy=False)
        view = observe_vessel(i, _rgb(run, i), owned, matrix)
        if view is not None:
            rays[i] = mask_contour_rays(owned, matrix)
            yield view


def _matching_mesh(
    run: Foundation,
    source: CanonicalMeshRecord,
    vertices: Points,
    faces: NDArray[np.int64],
    colors: NDArray[np.uint8] | None,
    evidence: dict[str, Any],
) -> CanonicalMeshRecord:
    root = run.loader.root
    folder = run.loader.path(source.artifact).parent
    path, metadata = folder / "matching.ply", folder / "matching.json"
    for dst in (path, metadata):
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
    payload = load_json(run.loader.path(source.metadata_artifact))
    v, f = validate_mesh(vertices, faces, min_vertices=3, min_faces=1)
    write_mesh_ply(path, v, f, colors)
    artifact = file_artifact(root, path, media_type="model/ply")
    lo, hi = v.min(0).tolist(), v.max(0).tolist()
    payload.update(
        mesh={
            "path": artifact.path,
            "sha256": artifact.sha256,
            "size_bytes": artifact.byte_count,
        },
        vertex_count=len(v),
        face_count=len(f),
        bounds_min=lo,
        bounds_max=hi,
        scene_shape={"source": source.to_dict(), **evidence},
    )
    return replace(
        source,
        artifact=artifact,
        metadata_artifact=json_contract_artifact(
            root, metadata.relative_to(root).as_posix(), payload
        ),
        vertex_count=len(v),
        face_count=len(f),
        bounds_min=tuple(lo),
        bounds_max=tuple(hi),
    )


def prepare_scene_shapes(
    root: Path, config: FullCog4DConfig, correspondences: CorrespondenceStageResult
) -> tuple[CompletionManifest, SceneShapes]:
    """Preserve original artifacts and return matching geometry in anchor space."""
    run = Foundation.read(root)
    completion = CompletionManifest.read_json(
        run.loader.root_file("completion_manifest.json")
    )
    shapes = SceneShapes()
    if len(run.sequence.frames) < 15 or not run.objects:
        return completion, shapes
    support = _preflight_grounding_support(
        completed={obj.track_id: obj for obj in run.objects.values()},
        track_manifest=run.tracks,
        correspondences=correspondences,
        min_correspondences=config.grounding.min_correspondences,
    )
    seed = config.foundation.pipeline.random_seed
    ground = config.grounding.sparse_solver()
    tracks = {t.track_uid: t for t in run.tracks.tracks}
    solutions: dict[str, TrackGroundingSolution] = {}
    plans = []
    skip = {}
    for plan in plan_completion(run):
        uid = plan.track_uid
        excluded = {p.reference.frame_index for p in plan.proposals}
        if plan.anchor is not None:
            excluded.add(plan.anchor)
        skip[uid] = excluded
        hypotheses = support.get(plan.track_id)
        if not hypotheses:
            continue
        try:
            solution = solve_track_grounding(hypotheses, ground)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not solution.converged or solution.scale_mode != "shared":
            continue
        solutions[uid] = solution
        ids = {o.frame_index for o in solution.observations} - excluded
        # select_projected_shape requires five independent validation frames.
        if sum(i // 10 % 3 == 1 for i in ids) >= 5:
            plans.append(plan)
            shapes.excluded[uid] = excluded
    output = run.loader.root / "proposals"
    if plans:
        _generate(run, config, tuple(plans), output)

    objects = list(completion.objects)
    for j, obj in enumerate(objects):
        uid, mesh = obj.track_uid, obj.mesh
        if mesh is None or uid not in skip:
            continue
        track, excluded = tracks[uid], skip[uid]
        initial = solutions.get(uid)
        path = run.loader.path(mesh.artifact)
        selected = None
        evidence: dict[str, Any] = {"seed": seed, "excluded": sorted(excluded)}
        if initial is not None and uid in shapes.excluded:
            batch, _ = build_matched_track(
                root,
                run.geometry,
                track,
                mesh,
                support[obj.track_id],
                initial.shared_scale,
                seed=seed,
            )
            choice = select_proposal_mesh(
                output,
                sequence_id=run.sequence.sequence_id,
                track_uid=uid,
                anchor=path,
                scale=initial.shared_scale,
                poses={o.frame_index: o.pose for o in initial.observations},
                observations={
                    i: frame
                    for i, frame in batch.source_frames.items()
                    if i not in excluded
                },
                seed=seed,
            )
            path, selected = choice.source, choice.vertices
            evidence["choice"] = asdict(choice.choice)
        v, faces, colors = read_ascii_mesh_ply(path)
        vertices = v.astype(float) if selected is None else selected
        outline = None
        if initial is not None:
            outline = correct_box_outline(
                run, track, vertices, faces, initial, excluded, seed=seed
            )
        if outline is not None:
            vertices = outline.vertices
            evidence["outline"] = outline.method
        elif len(track.observations) >= 24:
            rays: dict[int, Points] = {}
            vessel_seed = stable_seed(seed, uid)
            vessel = correct_handled_vessel(
                vertices,
                faces,
                _views(run, track, excluded, rays),
                rays,
                seed=vessel_seed,
                excluded=excluded,
            )
            if vessel is not None:
                shapes.vessels[uid] = vessel
                vertices = vessel.matching_vertices
                evidence["vessel"] = {
                    "seed": vessel_seed,
                    "train": list(vessel.shell.train),
                    "held": list(vessel.shell.held),
                }
        if selected is not None or outline is not None or uid in shapes.vessels:
            updated = _matching_mesh(run, mesh, vertices, faces, colors, evidence)
            objects[j] = replace(obj, mesh=updated)
    return replace(completion, objects=tuple(objects)), shapes
