"""Auditable image-and-prompt to visualization orchestration for COG4D."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from cog4d.full_config import FullCog4DConfig
from cog4d.input_prep import PreparedInputs, prepare_inputs
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.pipeline.full import FullRunResult, run_full
from cog4d.runtime.end_to_end_models import (
    EndToEndRequest,
    EndToEndResult,
    plain_value,
)
from cog4d.runtime.end_to_end_progress import EndToEndProgress
from cog4d.runtime.end_to_end_publish import (
    artifact_descriptor,
    publish_end_to_end_manifest,
)
from cog4d.runtime.real_pilot import (
    RealPilotVerificationReport,
    preflight_binding_errors,
    preflight_real_pilot,
    verify_real_pilot,
)
from cog4d.visualization import export_scene_video, visualize_run
from cog4d.visualization.models import SceneVideoResult, VisualizationResult

_SCHEMA_VERSION = "cog4d_end_to_end_v1"
_COMPLETE_SCHEMA_VERSION = "cog4d_end_to_end_complete_v1"


class EndToEndStageError(RuntimeError):
    """Raised after a workflow stage fails closed and records its failure."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(f"{stage}: {message}")
        self.stage = stage


def _configured_for_output(config: FullCog4DConfig, run_root: Path) -> FullCog4DConfig:
    return replace(
        config,
        foundation=replace(
            config.foundation,
            pipeline=replace(config.foundation.pipeline, output_root=str(run_root)),
        ),
    )


def _resolve_executable(value: str | Path, label: str) -> str:
    raw = str(value)
    resolved = shutil.which(raw)
    if resolved is None:
        candidate = Path(raw).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            resolved = str(candidate.resolve())
    if resolved is None:
        raise FileNotFoundError(f"{label} executable not found: {raw}")
    return resolved


def _prepare_output_root(request: EndToEndRequest) -> tuple[Path, Path]:
    frames_root = request.frames_dir.expanduser().resolve()
    if not frames_root.is_dir():
        raise FileNotFoundError(f"frames_dir is not a directory: {frames_root}")
    root = Path(os.path.abspath(request.output_root.expanduser()))
    for candidate in (root, *root.parents):
        if candidate.is_symlink():
            raise ValueError(f"output_root must not contain a symlink: {candidate}")
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"output_root must not already exist: {root}")
    if root == frames_root or frames_root in root.parents:
        raise ValueError("output_root must be outside the input frame directory")
    root.mkdir(parents=True, exist_ok=False)
    return root, frames_root


def _failure_report(
    root: Path,
    *,
    request: EndToEndRequest,
    stage: str,
    completed: Sequence[str],
    error: BaseException,
    timing_path: Path | None = None,
    timing_error: str | None = None,
) -> None:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "status": "failed",
        "failed_stage": stage,
        "completed_stages": list(completed),
        "sequence_id": request.sequence_id,
        "error": {"type": type(error).__name__, "message": str(error)},
        "claims": {"benchmark_validated": False, "quantitative_metrics": False},
    }
    if timing_path is not None and timing_path.is_file():
        try:
            payload["timing_report"] = artifact_descriptor(timing_path, root)
        except Exception as artifact_error:
            timing_error = f"{type(artifact_error).__name__}: {artifact_error}"
    if timing_error is not None:
        payload["timing_report_error"] = timing_error
    atomic_write_json(reports / "end_to_end_failure.json", payload)


def _require_ok(value: object, stage: str) -> None:
    if not bool(getattr(value, "ok", False)):
        errors = getattr(value, "errors", ())
        detail = "; ".join(str(item) for item in errors) or "verification failed"
        raise EndToEndStageError(stage, detail)


def _frame_count_closure(
    prepared: PreparedInputs,
    full: FullRunResult,
    pilot: RealPilotVerificationReport,
    visualization: VisualizationResult,
    video: SceneVideoResult,
) -> int:
    counts = {
        "input": len(prepared.sequence.frames),
        "full_scene": len(full.scene.frames),
        "pilot": pilot.frame_count,
        "visualization": visualization.counts.scene_frames,
        "video": video.frame_count,
    }
    if len(set(counts.values())) != 1:
        raise EndToEndStageError(
            "frame_count_closure", f"frame counts disagree: {counts}"
        )
    return counts["input"]


def run_end_to_end(request: EndToEndRequest) -> EndToEndResult:
    """Run a fresh, fail-closed COG4D experiment and publish terminal metadata."""

    try:
        ffmpeg = _resolve_executable(request.ffmpeg_bin, "ffmpeg")
        ffprobe = _resolve_executable(request.ffprobe_bin, "ffprobe")
    except FileNotFoundError as error:
        raise EndToEndStageError("tool_preflight", str(error)) from error
    root, frames_root = _prepare_output_root(request)
    inputs_root = root / "inputs"
    reports_root = root / "reports"
    run_root = root / "run"
    visualization_root = root / "visualization"
    timing_path = reports_root / "end_to_end_timings.json"
    config: FullCog4DConfig
    completed: list[str] = []
    progress: EndToEndProgress | None = None
    publication_committed = False
    stage = "prepare_inputs"
    try:
        progress = EndToEndProgress(sequence_id=request.sequence_id)
        with progress.stage(stage):
            reports_root.mkdir()
            config = _configured_for_output(request.config, run_root)
            atomic_write_json(root / "resolved_config.json", plain_value(config))
            prepared = prepare_inputs(
                frames_dir=frames_root,
                output_dir=inputs_root,
                sequence_id=request.sequence_id,
                camera_id=request.camera_id,
                frames_spec=request.frames_spec,
                fps=request.input_fps,
                start_index=request.start_index,
                frame_stride=request.frame_stride,
                num_frames=request.num_frames,
                queries_spec=request.queries_spec,
                seed_frame_id=request.seed_frame_id,
                threshold=request.threshold,
                track_token=request.track_token,
                text=request.text,
                box=request.box,
                point=request.point,
            )
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())

        stage = "preflight"
        with progress.stage(stage):
            preflight = preflight_real_pilot(
                sequence=prepared.sequence,
                queries=prepared.queries,
                config=config,
                run_root=run_root,
                input_base_dir=inputs_root,
                require_timestamps=request.require_timestamps,
                allow_mock=request.allow_mock,
                check_backend_assets=not request.defer_backend_asset_checks,
            )
            preflight_path = reports_root / "preflight.json"
            atomic_write_json(preflight_path, preflight.to_dict())
            _require_ok(preflight, stage)
            binding_errors = preflight_binding_errors(
                preflight_path,
                sequence=prepared.sequence,
                queries=prepared.queries,
                config=config,
                input_base_dir=inputs_root,
                require_backend_assets=not request.defer_backend_asset_checks,
            )
            if binding_errors:
                raise EndToEndStageError(stage, "; ".join(binding_errors))
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())

        stage = "run_full"
        with progress.stage(stage):
            full = run_full(
                sequence=prepared.sequence,
                queries=prepared.queries,
                config=config,
                output_root=run_root,
                input_base_dir=inputs_root,
            )
            _require_ok(full.verification, stage)
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())

        stage = "verify_pilot"
        with progress.stage(stage):
            pilot = verify_real_pilot(
                run_root,
                allow_mock=request.allow_mock,
                min_grounded_observations=request.min_grounded_observations,
                _verified_full_report=full.verification,
            )
            pilot_path = reports_root / "pilot_verification.json"
            atomic_write_json(pilot_path, pilot.to_dict())
            _require_ok(pilot, stage)
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())

        stage = "visualization"
        with progress.stage(stage):
            visualization = visualize_run(
                run_root,
                output_root=visualization_root,
                stage=request.visualization_stage,
                max_matches=request.max_matches,
                workers=request.visualization_workers,
            )
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())

        stage = "video"
        with progress.stage(stage):
            video = export_scene_video(
                visualization_root,
                fps=request.video_fps,
                ffmpeg_bin=ffmpeg,
                ffprobe_bin=ffprobe,
            )
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())

        stage = "frame_count_closure"
        with progress.stage(stage):
            frame_count = _frame_count_closure(
                prepared, full, pilot, visualization, video
            )
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())

        stage = "publish"
        with progress.stage(stage):
            publication = publish_end_to_end_manifest(
                schema_version=_SCHEMA_VERSION,
                root=root,
                run_root=run_root,
                timing_path=timing_path,
                request=request,
                config=config,
                prepared=prepared,
                preflight_path=preflight_path,
                pilot=pilot,
                pilot_path=pilot_path,
                visualization=visualization,
                video=video,
                frame_count=frame_count,
            )
            manifest_path = publication.manifest_path
            classification = publication.classification
        completed.append(stage)
        atomic_write_json(timing_path, progress.snapshot())
        timing_report = progress.finish_success()
        atomic_write_json(timing_path, timing_report)
        complete_path = root / "end_to_end_complete.json"
        result = EndToEndResult(
            output_root=root,
            run_root=run_root,
            visualization_root=visualization_root,
            video_path=video.output_path,
            report_path=manifest_path,
            timing_report_path=timing_path,
            complete_path=complete_path,
            sequence_id=prepared.sequence.sequence_id,
            frame_count=frame_count,
            query_count=len(prepared.queries.queries),
            classification=classification,
        )
        atomic_write_json(
            complete_path,
            {
                "schema_version": _COMPLETE_SCHEMA_VERSION,
                "status": "success",
                "sequence_id": prepared.sequence.sequence_id,
                "manifest_sha256": sha256_file(manifest_path),
                "timing_report_sha256": sha256_file(timing_path),
                "frame_count": frame_count,
                "video_sha256": sha256_file(video.output_path),
            },
        )
        publication_committed = True
        try:
            progress.announce_success()
        except Exception:
            pass
        return result
    except BaseException as error:
        if publication_committed:
            raise
        timing_error: str | None = None
        if progress is None:
            timing_error = "progress initialization failed before timing was available"
        else:
            try:
                timing_report = progress.finish_failure(stage, error)
                atomic_write_json(timing_path, timing_report)
                completed_value = timing_report.get("completed_stages")
                if isinstance(completed_value, list):
                    completed = [str(item) for item in completed_value]
            except Exception as report_error:
                timing_error = f"{type(report_error).__name__}: {report_error}"
        try:
            _failure_report(
                root,
                request=request,
                stage=stage,
                completed=completed,
                error=error,
                timing_path=timing_path,
                timing_error=timing_error,
            )
        except Exception as failure_report_error:
            error.add_note(
                "end-to-end failure reporting also failed: "
                f"{type(failure_report_error).__name__}: {failure_report_error}"
            )
        if isinstance(error, EndToEndStageError):
            raise
        if not isinstance(error, Exception):
            raise
        raise EndToEndStageError(stage, str(error)) from error


__all__ = [
    "EndToEndRequest",
    "EndToEndResult",
    "EndToEndStageError",
    "run_end_to_end",
]
