"""Post-hoc visualization pipeline for completed or partially completed runs."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from cog4d.io.artifacts import atomic_write_json
from cog4d.visualization.artifacts import (
    VisualizationSource,
    VisualizationSourceError,
    load_visualization_source,
)
from cog4d.visualization.completion import render_track_completions
from cog4d.visualization.composition import render_scene_composition
from cog4d.visualization.correspondence import render_correspondences
from cog4d.visualization.decomposition import render_scene_decomposition
from cog4d.visualization.grounding import render_joint_grounding
from cog4d.visualization.models import (
    CandidateRecord,
    CompletionRecord,
    GroundingRecord,
    ImageRecord,
    SceneFrameRecord,
    VisualizationCounts,
    VisualizationResult,
    VisualizationStage,
)


@dataclass(frozen=True, slots=True)
class _RenderBatch:
    images: tuple[ImageRecord, ...] = ()
    candidates: tuple[CandidateRecord, ...] = ()
    completions: tuple[CompletionRecord, ...] = ()
    grounding: tuple[GroundingRecord, ...] = ()
    scene_frames: tuple[SceneFrameRecord, ...] = ()
    decomposition_frames: int = 0
    correspondence_frames: int = 0
    grounding_observations: int = 0
    warnings: tuple[str, ...] = ()


def _run_render_tasks(
    tasks: tuple[Callable[[], _RenderBatch], ...],
    *,
    workers: int,
) -> tuple[_RenderBatch, ...]:
    if workers == 1 or len(tasks) == 1:
        return tuple(task() for task in tasks)
    with ThreadPoolExecutor(
        max_workers=min(workers, len(tasks)),
        thread_name_prefix="cog4d-visualization",
    ) as executor:
        futures = tuple(executor.submit(task) for task in tasks)
        # Consume in declaration order so reports remain byte-deterministic.
        return tuple(future.result() for future in futures)


def _all_stage_tasks(
    *,
    source: VisualizationSource,
    staging: Path,
    frame_ids: tuple[str, ...] | None,
    track_uids: tuple[str, ...] | None,
    max_matches: int,
) -> tuple[Callable[[], _RenderBatch], ...]:
    tasks: list[Callable[[], _RenderBatch]] = []

    def decomposition_task() -> _RenderBatch:
        records, frame_count, warnings = render_scene_decomposition(
            source,
            staging,
            frame_ids=frame_ids,
            track_uids=track_uids,
        )
        return _RenderBatch(
            images=tuple(records),
            decomposition_frames=frame_count,
            warnings=tuple(warnings),
        )

    tasks.append(decomposition_task)

    if source.completion is not None:

        def completion_task() -> _RenderBatch:
            try:
                records, completions, warnings = render_track_completions(
                    source,
                    staging,
                    frame_ids=frame_ids,
                    track_uids=track_uids,
                )
                return _RenderBatch(
                    images=tuple(records),
                    completions=tuple(completions),
                    warnings=tuple(warnings),
                )
            except (OSError, TypeError, ValueError) as error:
                shutil.rmtree(staging / "track_completion", ignore_errors=True)
                return _RenderBatch(
                    warnings=(f"track completion visualization unavailable: {error}",)
                )

        tasks.append(completion_task)

    if source.hypotheses:

        def correspondence_task() -> _RenderBatch:
            records, candidates, frame_count = render_correspondences(
                source,
                staging,
                frame_ids=frame_ids,
                track_uids=track_uids,
                max_matches=max_matches,
            )
            return _RenderBatch(
                images=tuple(records),
                candidates=tuple(candidates),
                correspondence_frames=frame_count,
            )

        tasks.append(correspondence_task)

    if source.grounded_tracks:

        def grounding_task() -> _RenderBatch:
            try:
                records, grounding, observation_count = render_joint_grounding(
                    source,
                    staging,
                    frame_ids=frame_ids,
                    track_uids=track_uids,
                )
                return _RenderBatch(
                    images=tuple(records),
                    grounding=tuple(grounding),
                    grounding_observations=observation_count,
                )
            except (OSError, TypeError, ValueError) as error:
                shutil.rmtree(staging / "grounding", ignore_errors=True)
                return _RenderBatch(
                    warnings=(f"joint grounding visualization unavailable: {error}",)
                )

        tasks.append(grounding_task)

    if source.full_scene is not None:

        def composition_task() -> _RenderBatch:
            try:
                records, frames, warnings = render_scene_composition(
                    source,
                    staging,
                    frame_ids=frame_ids,
                    track_uids=track_uids,
                )
                return _RenderBatch(
                    images=tuple(records),
                    scene_frames=tuple(frames),
                    warnings=tuple(warnings),
                )
            except (OSError, TypeError, ValueError) as error:
                shutil.rmtree(staging / "scene_composition", ignore_errors=True)
                return _RenderBatch(
                    warnings=(f"scene composition visualization unavailable: {error}",)
                )

        tasks.append(composition_task)
    return tuple(tasks)


def _default_output(run_root: Path) -> Path:
    return run_root.parent / f"{run_root.name}_visualizations"


def _lexical_absolute(path: Path) -> Path:
    """Normalize a path lexically without following symbolic links."""

    return Path(os.path.abspath(path.expanduser()))


def _reject_output_symlinks(output_root: Path) -> None:
    """Reject existing symlinks, including dangling ones, in an output path."""

    for candidate in (output_root, *output_root.parents):
        if candidate.is_symlink():
            raise ValueError(
                "visualization output must not contain a symbolic-link component: "
                f"{candidate}"
            )


def _validate_destination(run_root: Path, output_root: Path) -> None:
    if output_root == run_root or run_root in output_root.parents:
        raise ValueError("visualization output must be outside the source run root")
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"visualization output already exists: {output_root}")


def _publish_staging(staging: Path, destination: Path) -> None:
    """Publish only to a still-unused lexical destination."""

    _reject_output_symlinks(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"visualization output already exists: {destination}")
    staging.rename(destination)


def _report_payload(
    *,
    source_root: Path,
    source_manifest_sha256: str,
    sequence_id: str,
    stage: VisualizationStage,
    max_matches: int,
    frame_ids: tuple[str, ...] | None,
    track_uids: tuple[str, ...] | None,
    counts: VisualizationCounts,
    images: tuple[ImageRecord, ...],
    candidates: tuple[CandidateRecord, ...],
    completions: tuple[CompletionRecord, ...],
    grounding: tuple[GroundingRecord, ...],
    scene_frames: tuple[SceneFrameRecord, ...],
    warnings: tuple[str, ...],
) -> dict[str, object]:
    return {
        "schema_version": "cog4d_visualization_v1",
        "status": "success",
        "sequence_id": sequence_id,
        "source_run_root": str(source_root),
        "source_manifest_sha256": source_manifest_sha256,
        "stage": stage,
        "parameters": {
            "max_matches": max_matches,
            "frame_ids": list(frame_ids) if frame_ids is not None else None,
            "track_uids": list(track_uids) if track_uids is not None else None,
        },
        "counts": counts.to_dict(),
        "images": [item.to_dict() for item in images],
        "track_completions": [item.to_dict() for item in completions],
        "correspondence_candidates": [item.to_dict() for item in candidates],
        "grounded_tracks": [item.to_dict() for item in grounding],
        "scene_composition_frames": [item.to_dict() for item in scene_frames],
        "warnings": list(warnings),
    }


def visualize_run(
    run_root: Path,
    *,
    output_root: Path | None = None,
    stage: VisualizationStage = "all",
    frame_ids: tuple[str, ...] | None = None,
    track_uids: tuple[str, ...] | None = None,
    max_matches: int = 200,
    workers: int = 1,
) -> VisualizationResult:
    """Render deterministic debug views without rerunning any model backend."""

    if stage not in {"all", "scene", "decomposition", "correspondence"}:
        raise ValueError(f"unsupported visualization stage: {stage}")
    if max_matches <= 0:
        raise ValueError("max_matches must be positive")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("visualization workers must be a positive integer")
    if workers > 8:
        raise ValueError("visualization workers must be at most 8")
    lexical_run_root = _lexical_absolute(run_root)
    if lexical_run_root.is_symlink():
        raise VisualizationSourceError(
            f"run root must not be a symbolic link: {lexical_run_root}"
        )
    source_root = lexical_run_root.resolve()
    destination = _lexical_absolute(output_root or _default_output(source_root))
    _reject_output_symlinks(destination)
    _validate_destination(source_root, destination)
    source = load_visualization_source(lexical_run_root, stage=stage)

    destination.parent.mkdir(parents=True, exist_ok=True)
    _reject_output_symlinks(destination)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.staging-",
            dir=destination.parent,
        )
    )
    images: list[ImageRecord] = []
    candidates: tuple[CandidateRecord, ...] = ()
    completions: tuple[CompletionRecord, ...] = ()
    grounding: tuple[GroundingRecord, ...] = ()
    scene_frames: tuple[SceneFrameRecord, ...] = ()
    decomposition_frames = 0
    correspondence_frames = 0
    grounding_observations = 0
    runtime_warnings: list[str] = []
    try:
        if stage == "all":
            batches = _run_render_tasks(
                _all_stage_tasks(
                    source=source,
                    staging=staging,
                    frame_ids=frame_ids,
                    track_uids=track_uids,
                    max_matches=max_matches,
                ),
                workers=workers,
            )
            for batch in batches:
                images.extend(batch.images)
                candidates += batch.candidates
                completions += batch.completions
                grounding += batch.grounding
                scene_frames += batch.scene_frames
                decomposition_frames += batch.decomposition_frames
                correspondence_frames += batch.correspondence_frames
                grounding_observations += batch.grounding_observations
                runtime_warnings.extend(batch.warnings)
        elif stage == "decomposition":
            records, decomposition_frames, decomposition_warnings = (
                render_scene_decomposition(
                    source,
                    staging,
                    frame_ids=frame_ids,
                    track_uids=track_uids,
                )
            )
            images.extend(records)
            runtime_warnings.extend(decomposition_warnings)
        elif stage == "correspondence" and source.hypotheses:
            records, candidates, correspondence_frames = render_correspondences(
                source,
                staging,
                frame_ids=frame_ids,
                track_uids=track_uids,
                max_matches=max_matches,
            )
            images.extend(records)
        elif stage == "scene" and source.full_scene is not None:
            records, scene_frames, scene_warnings = render_scene_composition(
                source,
                staging,
                frame_ids=frame_ids,
                track_uids=track_uids,
            )
            images.extend(records)
            runtime_warnings.extend(scene_warnings)
        if not images:
            details = "; ".join(source.warnings)
            if details:
                raise ValueError(
                    "visualization produced no source records: " + details
                )
            raise ValueError("visualization filters selected no source records")
        counts = VisualizationCounts(
            decomposition_frames=decomposition_frames,
            completion_tracks=len(completions),
            correspondence_frames=correspondence_frames,
            correspondence_candidates=len(candidates),
            grounding_tracks=len(grounding),
            grounding_observations=grounding_observations,
            scene_frames=len(scene_frames),
            images=len(images),
        )
        atomic_write_json(
            staging / "visualization_report.json",
            _report_payload(
                source_root=source.root,
                source_manifest_sha256=source.source_manifest_sha256,
                sequence_id=source.sequence.sequence_id,
                stage=stage,
                max_matches=max_matches,
                frame_ids=frame_ids,
                track_uids=track_uids,
                counts=counts,
                images=tuple(images),
                candidates=candidates,
                completions=completions,
                grounding=grounding,
                scene_frames=scene_frames,
                warnings=source.warnings + tuple(runtime_warnings),
            ),
        )
        _publish_staging(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return VisualizationResult(
        output_root=destination,
        status="success",
        counts=counts,
        report_path=destination / "visualization_report.json",
    )
