"""Track-level joint grounding and persistent object-state materialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cog4d.composition import build_grounded_track
from cog4d.config import config_hash
from cog4d.contracts import (
    CanonicalObjectRecord,
    CompletionManifest,
    CompletionStatus,
    FileArtifact,
    GeometryManifest,
    GroundedTrack,
    ObservationStatus,
    TrackManifest,
    json_sha256,
)
from cog4d.contracts.full_run import GroundingArtifactRecord, grounding_manifest_payload
from cog4d.contracts.geometry import CoordinateMetadata
from cog4d.contracts.grounding_outcome import GroundingTrackOutcome
from cog4d.full_config import FullCog4DConfig
from cog4d.grounding import HypothesisData, solve_track_grounding
from cog4d.grounding.models import TrackGroundingSolution
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.io import json_contract_artifact
from cog4d.io.artifacts import atomic_write_json
from cog4d.pipeline.correspondence_stage import CorrespondenceStageResult

if TYPE_CHECKING:
    from cog4d.pipeline.scene_shapes import SceneShapes


@dataclass(frozen=True, slots=True)
class GroundedTrackStageArtifact:
    track_id: int
    grounded_track: GroundedTrack
    artifact: FileArtifact


@dataclass(frozen=True, slots=True)
class GroundingStageResult:
    tracks: tuple[GroundedTrack, ...]
    artifacts: tuple[GroundedTrackStageArtifact, ...]
    unavailable_tracks: tuple[str, ...] = ()
    outcomes: tuple[GroundingTrackOutcome, ...] = ()


def run_grounding_stage(
    *,
    track_manifest: TrackManifest,
    completion: CompletionManifest,
    correspondences: CorrespondenceStageResult,
    scene_coordinate: CoordinateMetadata,
    config: FullCog4DConfig,
    output_root: Path,
    completion_config_hash: str | None = None,
    geometry: GeometryManifest | None = None,
    scene_shapes: SceneShapes | None = None,
) -> GroundingStageResult:
    """Jointly choose candidate support and estimate one persistent track state."""

    _preflight_sequence_identity(
        track_manifest=track_manifest,
        completion=completion,
        correspondences=correspondences,
    )
    foundation_hash = completion_config_hash or config_hash(config.foundation)
    grounding_hash = config_hash(config.grounding)
    origins = None
    if config.grounding.selection_algorithm == "direct_completion_lateral_v1":
        if geometry is None or geometry.sequence_id != track_manifest.sequence_id:
            raise ValueError("Lateral recovery requires matching camera geometry")
        origins = {
            frame.frame_id: np.asarray(frame.t_world_from_camera, dtype=float)[:3, 3]
            for frame in geometry.frames
        }
    completion_hash = json_sha256(completion)
    completed = {
        item.track_id: item
        for item in completion.objects
        if item.status is CompletionStatus.SUCCESS and item.mesh is not None
    }
    track_by_id = {item.track_id: item for item in track_manifest.tracks}
    eligible = _preflight_grounding_support(
        completed=completed,
        track_manifest=track_manifest,
        correspondences=correspondences,
        min_correspondences=config.grounding.min_correspondences,
    )
    solved: list[tuple[CanonicalObjectRecord, TrackGroundingSolution]] = []
    failures: list[str] = []
    outcomes: list[GroundingTrackOutcome] = []
    for track_id, item in sorted(completed.items()):
        source_track = track_by_id.get(track_id)
        if source_track is None or source_track.track_uid != item.track_uid:
            raise ValueError("completion/track identities disagree")
        hypotheses = eligible.get(track_id)
        eligible_count = len(
            {hypothesis.frame_index for hypothesis in hypotheses or ()}
        )
        if not hypotheses:
            message = f"track {track_id}: no observation has solver-eligible support"
            failures.append(message)
            outcomes.append(
                GroundingTrackOutcome(
                    track_manifest.sequence_id,
                    track_id,
                    item.track_uid,
                    "failed",
                    "no_eligible_support",
                    message,
                    0,
                    0,
                    0,
                )
            )
            continue
        support = None
        retained: dict[int, VisibleFrame] = {}
        if config.grounding.uses_dense_support:
            from cog4d.pipeline.dense_support import make_dense_support

            if (
                geometry is None
                or geometry.sequence_id != track_manifest.sequence_id
                or geometry.input_manifest_sha256
                != track_manifest.input_manifest_sha256
                or item.mesh is None
            ):
                raise ValueError("dense refinement requires matching geometry and mesh")
            support = make_dense_support(
                output_root,
                geometry,
                source_track,
                item.mesh,
                hypotheses,
                config.foundation.pipeline.random_seed,
                use_geometry_seed=config.grounding.uses_neighbor_centroid,
                retain=retained if config.grounding.refines_canonical_axes else None,
            )
        try:
            if config.grounding.uses_axis_correction:
                from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
                from cog4d.io.mesh import read_ascii_mesh_ply
                from cog4d.visualization.artifacts import ArtifactLoader

                assert item.mesh is not None
                path = ArtifactLoader(output_root).path(item.mesh.artifact)
                vertices, faces, _ = read_ascii_mesh_ply(path)
                seed = stable_seed(
                    config.foundation.pipeline.random_seed, item.track_uid
                )
                center = sample_mesh_surface(vertices, faces, 8192, seed).mean(axis=0)
                solution = solve_track_grounding(
                    hypotheses,
                    config.grounding,
                    surface_center=center,
                    camera_origins=origins,
                )
            elif support is None:
                solution = solve_track_grounding(
                    hypotheses, config.grounding.sparse_solver()
                )
            else:
                solution = solve_track_grounding(
                    hypotheses, config.grounding, dense_support=support
                )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            message = f"track {track_id}: {type(error).__name__}: {error}".strip()
            failures.append(message)
            outcomes.append(
                GroundingTrackOutcome(
                    track_manifest.sequence_id,
                    track_id,
                    item.track_uid,
                    "failed",
                    "solver_error",
                    message,
                    eligible_count,
                    0,
                    0,
                )
            )
            continue
        if not solution.converged:
            message = (
                f"track {track_id}: joint grounding did not converge in "
                f"{solution.iterations} iterations"
            )
            failures.append(message)
            outcomes.append(
                GroundingTrackOutcome(
                    track_manifest.sequence_id,
                    track_id,
                    item.track_uid,
                    "failed",
                    "not_converged",
                    message,
                    eligible_count,
                    len(solution.observations),
                    solution.iterations,
                )
            )
            continue
        if item.mesh is None:
            raise AssertionError("successful completion record lost its mesh")
        if config.grounding.refines_canonical_axes:
            from cog4d.grounding.shape_artifact import fit_shape_artifact

            refined = fit_shape_artifact(
                output_root,
                item.mesh,
                solution,
                retained,
                config.foundation.pipeline.random_seed,
                grounding_hash,
            )
            # The input completion manifest remains the correspondence source.
            item = replace(item, mesh=refined)
        solved.append((item, solution))
        outcomes.append(
            GroundingTrackOutcome(
                track_manifest.sequence_id,
                track_id,
                item.track_uid,
                "success",
                "grounded",
                "joint grounding converged",
                eligible_count,
                len(solution.observations),
                solution.iterations,
            )
        )
    if config.grounding.refines_scene and solved:
        from cog4d.pipeline.scene_refinement import refine_solutions

        if scene_shapes is None or geometry is None:
            raise ValueError("scene refinement requires shape and geometry stages")
        solved = refine_solutions(
            output_root, geometry, track_by_id, eligible, solved, config,
            scene_shapes, correspondences.matching_meshes,
        )
    if not solved:
        atomic_write_json(
            output_root / "grounding_manifest.json",
            grounding_manifest_payload(
                sequence_id=track_manifest.sequence_id,
                config_hash=grounding_hash,
                records=(),
                outcomes=tuple(outcomes),
                grounding_config=asdict(config.grounding),
            ),
        )
        detail = "; ".join(failures) or "no completed track has supported observations"
        raise RuntimeError(
            "Track grounding produced no converged persistent object states: " + detail
        )

    results: list[GroundedTrackStageArtifact] = []
    for item, solution in solved:
        if item.mesh is None:
            raise AssertionError("successful completion record lost its mesh")
        grounded = build_grounded_track(
            solution=solution,
            track_id=item.track_id,
            canonical_mesh=item.mesh,
            scene_coordinate=scene_coordinate,
            completion_manifest_sha256=completion_hash,
            completion_config_hash=foundation_hash,
            grounding_config_hash=grounding_hash,
        )
        artifact = json_contract_artifact(
            output_root,
            f"grounding/{item.track_uid}/grounded_track.json",
            grounded,
        )
        results.append(
            GroundedTrackStageArtifact(
                track_id=item.track_id,
                grounded_track=grounded,
                artifact=artifact,
            )
        )
    records = tuple(
        GroundingArtifactRecord(
            sequence_id=item.grounded_track.sequence_id,
            track_id=item.track_id,
            track_uid=item.grounded_track.track_uid,
            grounded_track=item.artifact,
            grounded_track_sha256=json_sha256(item.grounded_track),
            selected_hypothesis_sha256s=tuple(
                observation.hypothesis_sha256
                for observation in item.grounded_track.trajectory.observations
            ),
        )
        for item in results
    )
    atomic_write_json(
        output_root / "grounding_manifest.json",
        grounding_manifest_payload(
            sequence_id=track_manifest.sequence_id,
            config_hash=grounding_hash,
            records=records,
            outcomes=tuple(outcomes),
            grounding_config=asdict(config.grounding),
        ),
    )
    return GroundingStageResult(
        tracks=tuple(item.grounded_track for item in results),
        artifacts=tuple(results),
        unavailable_tracks=tuple(failures),
        outcomes=tuple(outcomes),
    )


def _preflight_sequence_identity(
    *,
    track_manifest: TrackManifest,
    completion: CompletionManifest,
    correspondences: CorrespondenceStageResult,
) -> None:
    """Reject cross-sequence evidence before solving or materializing artifacts."""

    expected = track_manifest.sequence_id
    if completion.sequence_id != expected:
        raise RuntimeError(
            "Grounding identity preflight failed: completion sequence_id "
            f"{completion.sequence_id!r} does not match track manifest "
            f"sequence_id {expected!r}"
        )
    for track_id, hypotheses in sorted(correspondences.hypotheses_by_track.items()):
        for hypothesis in hypotheses:
            if hypothesis.sequence_id != expected:
                raise RuntimeError(
                    "Grounding identity preflight failed: correspondence "
                    f"hypothesis for track {track_id}, frame "
                    f"{hypothesis.frame_id}[{hypothesis.frame_index}] has "
                    f"sequence_id {hypothesis.sequence_id!r}; expected "
                    f"{expected!r}"
                )


def _preflight_grounding_support(
    *,
    completed: dict[int, CanonicalObjectRecord],
    track_manifest: TrackManifest,
    correspondences: CorrespondenceStageResult,
    min_correspondences: int,
) -> dict[int, tuple[HypothesisData, ...]]:
    """Build the paper-defined supported observation domain for each track.

    An accepted upstream observation belongs to the grounding domain only when
    at least one candidate has enough 3D support for a numerically valid fit.
    Unsupported observations receive no pose; they do not invalidate supported
    observations from the same track.
    """

    persisted = {item.track_id: item for item in track_manifest.tracks}
    eligible_by_track: dict[int, tuple[HypothesisData, ...]] = {}
    for track_id, completed_object in sorted(completed.items()):
        track = persisted.get(track_id)
        track_uid = completed_object.track_uid
        if track is None or track.track_uid != track_uid:
            raise RuntimeError(
                "Grounding support preflight failed: "
                f"track {track_id} ({track_uid}) has no matching persisted track"
            )
        expected = {
            (item.frame_index, item.frame_id)
            for item in track.observations
            if item.status is ObservationStatus.ACCEPTED
        }
        retained = tuple(
            item
            for item in correspondences.hypotheses_by_track.get(track_id, ())
            if len(item.canonical_points) >= min_correspondences
            and (item.frame_index, item.frame_id) in expected
            and item.track_uid == track_uid
        )
        if retained:
            eligible_by_track[track_id] = retained
    return eligible_by_track
