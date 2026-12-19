"""Command-line interface for COG4D pipelines and artifact verification."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cog4d.config import (
    Cog4DConfig,
    cog4d_config_from_mapping,
    default_config_dir,
)
from cog4d.contracts import ObjectQueries, SequenceManifest
from cog4d.full_config import (
    FullCog4DConfig,
    full_config_from_mapping,
)
from cog4d.input_prep import prepare_inputs
from cog4d.io.artifacts import atomic_write_json
from cog4d.pipeline.v1 import run_v1
from cog4d.runtime.completion_proposals import add_parser as add_proposals_parser
from cog4d.runtime.dataset_inputs import add_parser as add_dataset_parser
from cog4d.runtime.end_to_end_cli import add_parser as add_end_to_end_parser
from cog4d.runtime.reconstruct import add_parser as add_reconstruct_parser
from cog4d.runtime.server_profile_cli import add_parser as add_server_profile_parser
from cog4d.runtime.verify import VerificationReport, verify_run


class _FullRunLike(Protocol):
    """Minimal result surface required by the command-line frontend."""

    output_root: Path
    verification: VerificationReport


class _EvaluationRunLike(Protocol):
    """Minimal evaluation result surface required by the CLI."""

    output_root: Path
    results: Any
    verification: VerificationReport


class _ReportLike(Protocol):
    """Serializable status report returned by delayed pilot entrypoints."""

    @property
    def ok(self) -> bool: ...

    def to_dict(self) -> dict[str, Any]: ...


def _compose_mapping(
    config_name: str,
    config_dir: Path | None,
) -> Mapping[str, object]:
    directory = (config_dir or default_config_dir()).resolve()
    with initialize_config_dir(version_base=None, config_dir=str(directory)):
        composed = compose(config_name=config_name)
    container = OmegaConf.to_container(composed, resolve=True)
    if not isinstance(container, Mapping):
        raise TypeError("Hydra configuration root must be a mapping")
    return cast(Mapping[str, object], container)


def _runtime_mapping(data: Mapping[str, object]) -> Mapping[str, object]:
    """Remove Hydra-only composition sections before dataclass validation."""

    runtime = dict(data)
    runtime.pop("paths", None)
    return runtime


def load_config(config_name: str, config_dir: Path | None = None) -> Cog4DConfig:
    composed = _compose_mapping(config_name, config_dir)
    return cog4d_config_from_mapping(_runtime_mapping(composed))


def load_full_config(
    config_name: str,
    config_dir: Path | None = None,
) -> FullCog4DConfig:
    """Compose and validate a complete-pipeline Hydra configuration."""

    composed = _compose_mapping(config_name, config_dir)
    return full_config_from_mapping(_runtime_mapping(composed))


def _with_full_output(config: FullCog4DConfig, output: Path) -> FullCog4DConfig:
    return replace(
        config,
        foundation=replace(
            config.foundation,
            pipeline=replace(
                config.foundation.pipeline,
                output_root=str(output),
            ),
        ),
    )


def _run_command(args: argparse.Namespace) -> int:
    sequence = SequenceManifest.read_json(args.sequence)
    queries = ObjectQueries.read_json(args.queries)
    if getattr(args, "use_full_profile", False):
        if args.output.exists() and (
            not args.output.is_dir() or any(args.output.iterdir())
        ):
            raise FileExistsError(f"Use a new output directory: {args.output}")
        config = load_full_config(args.config_name, args.config_dir).foundation
    else:
        config = load_config(args.config_name, args.config_dir)
    if args.output is not None:
        config = replace(
            config,
            pipeline=replace(config.pipeline, output_root=str(args.output)),
        )
    result = run_v1(
        sequence=sequence,
        queries=queries,
        config=config,
        output_root=args.output,
        input_base_dir=args.sequence.parent,
    )
    print(
        json.dumps(
            {
                "status": result.verification.status,
                "output_root": str(result.output_root),
                "counts": result.run_manifest.counts.to_dict(),
                "checked_artifacts": result.verification.checked_artifacts,
            },
            sort_keys=True,
        )
    )
    return 0


def _verify_command(args: argparse.Namespace) -> int:
    report = verify_run(args.run_root)
    print(json.dumps(report.to_dict(), sort_keys=True))
    return 0 if report.ok else 1


def _run_full_command(args: argparse.Namespace) -> int:
    sequence = SequenceManifest.read_json(args.sequence)
    queries = ObjectQueries.read_json(args.queries)
    config = load_full_config(args.config_name, args.config_dir)
    if args.output is not None:
        config = _with_full_output(config, args.output)
    preflight_report = getattr(args, "preflight_report", None)
    if preflight_report is not None:
        pilot_module = import_module("cog4d.runtime.real_pilot")
        binding_errors = pilot_module.preflight_binding_errors(
            preflight_report,
            sequence=sequence,
            queries=queries,
            config=config,
            input_base_dir=args.sequence.parent,
        )
        if binding_errors:
            print(
                json.dumps(
                    {"status": "failed", "errors": binding_errors},
                    sort_keys=True,
                )
            )
            return 1
    module = import_module("cog4d.pipeline.full")
    run_full = cast(Any, module.run_full)
    result = cast(
        _FullRunLike,
        run_full(
            sequence=sequence,
            queries=queries,
            config=config,
            output_root=args.output,
            input_base_dir=args.sequence.parent,
        ),
    )
    print(
        json.dumps(
            {
                "status": result.verification.status,
                "output_root": str(result.output_root),
                "checked_artifacts": result.verification.checked_artifacts,
            },
            sort_keys=True,
        )
    )
    return 0 if result.verification.ok else 1


def _verify_full_command(args: argparse.Namespace) -> int:
    module = import_module("cog4d.runtime.full_verify")
    verify_full_run = cast(Any, module.verify_full_run)
    report = cast(VerificationReport, verify_full_run(args.run_root))
    print(json.dumps(report.to_dict(), sort_keys=True))
    return 0 if report.ok else 1


def _evaluate_full_command(args: argparse.Namespace) -> int:
    config_module = import_module("cog4d.evaluation.config")
    pipeline_module = import_module("cog4d.evaluation.pipeline")
    protocol = config_module.load_evaluation_protocol(args.evaluation_config)
    result = cast(
        _EvaluationRunLike,
        pipeline_module.evaluate_full_runs(
            run_roots=tuple(args.run_roots),
            ground_truth_manifest_path=args.ground_truth,
            output_root=args.output,
            protocol=protocol,
            **(
                {"visibility_support_path": args.visibility_support}
                if getattr(args, "visibility_support", None) is not None
                else {}
            ),
        ),
    )
    print(
        json.dumps(
            {
                "status": result.verification.status,
                "output_root": str(result.output_root),
                "checked_artifacts": result.verification.checked_artifacts,
                "oa": result.results.dataset.oa.to_dict(),
                "sg": result.results.dataset.sg.to_dict(),
            },
            sort_keys=True,
        )
    )
    return 0 if result.verification.ok else 1


def _verify_evaluation_command(args: argparse.Namespace) -> int:
    module = import_module("cog4d.runtime.evaluation_verify")
    report = cast(VerificationReport, module.verify_evaluation(args.evaluation_root))
    print(json.dumps(report.to_dict(), sort_keys=True))
    return 0 if report.ok else 1


def _emit_report(report: _ReportLike, path: Path | None) -> int:
    payload = report.to_dict()
    if path is not None:
        atomic_write_json(path, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if report.ok else 1


def _prepare_inputs_command(args: argparse.Namespace) -> int:
    prepared = prepare_inputs(
        frames_dir=args.frames_dir,
        output_dir=args.output_dir,
        sequence_id=args.sequence_id,
        camera_id=args.camera_id,
        frames_spec=args.frames_spec,
        fps=args.fps,
        start_index=args.start_index,
        frame_stride=args.frame_stride,
        num_frames=args.num_frames,
        queries_spec=args.queries_spec,
        seed_frame_id=args.seed_frame_id,
        threshold=args.threshold,
        track_token=args.track_token,
        text=args.text,
        box=args.box,
        point=args.point,
    )
    print(
        json.dumps(
            {
                "frame_count": len(prepared.sequence.frames),
                "queries_path": str(prepared.queries_path),
                "query_count": len(prepared.queries.queries),
                "sequence_id": prepared.sequence.sequence_id,
                "sequence_path": str(prepared.sequence_path),
                "status": "prepared",
            },
            sort_keys=True,
        )
    )
    return 0


def _preflight_pilot_command(args: argparse.Namespace) -> int:
    if args.report is not None:
        run_root = args.run_root.expanduser().resolve()
        report_path = args.report.expanduser().resolve()
        if report_path == run_root or run_root in report_path.parents:
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "errors": [
                            "preflight report must be outside the prospective run root"
                        ],
                    },
                    sort_keys=True,
                )
            )
            return 1
    sequence = SequenceManifest.read_json(args.sequence)
    queries = ObjectQueries.read_json(args.queries)
    config = load_full_config(args.config_name, args.config_dir)
    config = _with_full_output(config, args.run_root)
    module = import_module("cog4d.runtime.real_pilot")
    report = cast(
        _ReportLike,
        module.preflight_real_pilot(
            sequence=sequence,
            queries=queries,
            config=config,
            run_root=args.run_root,
            input_base_dir=args.sequence.parent,
            require_timestamps=args.require_timestamps,
            allow_mock=args.allow_mock,
            check_backend_assets=args.check_backend_assets,
        ),
    )
    return _emit_report(report, args.report)


def _verify_pilot_command(args: argparse.Namespace) -> int:
    module = import_module("cog4d.runtime.real_pilot")
    report = cast(
        _ReportLike,
        module.verify_real_pilot(
            args.run_root,
            allow_mock=args.allow_mock,
            min_grounded_observations=args.min_grounded_observations,
        ),
    )
    return _emit_report(report, args.report)


def _visualize_run_command(args: argparse.Namespace) -> int:
    module = import_module("cog4d.visualization")
    result = module.visualize_run(
        args.run_root,
        output_root=args.output,
        stage=args.stage,
        frame_ids=tuple(args.frame) if args.frame else None,
        track_uids=tuple(args.track) if args.track else None,
        max_matches=args.max_matches,
    )
    print(
        json.dumps(
            {
                "status": result.status,
                "output_root": str(result.output_root),
                "report": str(result.report_path),
                "counts": result.counts.to_dict(),
            },
            sort_keys=True,
        )
    )
    return 0


def _export_scene_video_command(args: argparse.Namespace) -> int:
    module = import_module("cog4d.visualization")
    result = module.export_scene_video(
        args.visualization_root,
        output_path=args.output,
        fps=args.fps,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=args.ffprobe_bin,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "status": "success",
                "output": str(result.output_path),
                "sidecar": str(result.sidecar_path),
                "frame_count": result.frame_count,
                "fps": result.fps,
                "codec": result.codec,
                "pixel_format": result.pixel_format,
                "width": result.width,
                "height": result.height,
                "duration_seconds": result.duration_seconds,
                "sha256": result.sha256,
                "byte_count": result.byte_count,
                "source_report_sha256": result.source_report_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


def _replay_grounding_command(args: argparse.Namespace) -> int:
    config = load_full_config(args.config_name, args.config_dir)
    # Foundation provenance currently includes its operational output root.
    # Rebind it to the immutable source run before checking stage identity.
    config = _with_full_output(config, args.source_root.expanduser().resolve())
    module = import_module("cog4d.runtime.grounding_replay")
    result = module.replay_grounding(
        source_root=args.source_root,
        output_root=args.output,
        config=config,
    )
    print(
        json.dumps(
            {
                "status": "success",
                "output_root": str(result.output_root),
                "grounded_tracks": len(result.grounding.tracks),
                "scene_frames": len(result.scene.frames),
                "diagnostics": str(result.diagnostics_path),
                "verified": result.verification.ok,
            },
            sort_keys=True,
        )
    )
    return 0


def _resume_full_command(args: argparse.Namespace) -> int:
    config = load_full_config(args.config_name, args.config_dir)
    module = import_module("cog4d.runtime.foundation_resume")
    result = module.resume_full_from_foundation(
        run_root=args.run_root,
        config=config,
    )
    print(
        json.dumps(
            {
                "status": "success",
                "output_root": str(result.output_root),
                "grounded_tracks": len(result.grounding.tracks),
                "scene_frames": len(result.scene.frames),
                "verified": result.verification.ok,
            },
            sort_keys=True,
        )
    )
    return 0


def _add_run_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_config_name: str,
    require_output: bool = False,
) -> None:
    parser.add_argument("sequence", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--config-name", default=default_config_name)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--output", type=Path, required=require_output)


def _add_prepare_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument("--camera-id", default="camera_0")
    parser.add_argument("--frames-spec", type=Path)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--num-frames", "--max-frames", type=int)
    parser.add_argument("--seed-frame-id")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--track-token", default="object_0")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--queries-spec", type=Path)
    prompt.add_argument("--text")
    prompt.add_argument(
        "--box",
        nargs=4,
        type=float,
        metavar=("X0", "Y0", "X1", "Y1"),
    )
    prompt.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cog4d", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser(
        "prepare-inputs",
        help="author validated sequence and object-query manifests",
    )
    _add_prepare_input_arguments(prepare_parser)
    prepare_parser.set_defaults(handler=_prepare_inputs_command)

    add_dataset_parser(subparsers)
    add_proposals_parser(subparsers)
    add_end_to_end_parser(subparsers)
    add_reconstruct_parser(subparsers)
    add_server_profile_parser(subparsers)

    run_parser = subparsers.add_parser("run-v1", help="run the V1 pipeline")
    _add_run_arguments(run_parser, default_config_name="mock")
    run_parser.set_defaults(handler=_run_command)

    foundation_parser = subparsers.add_parser(
        "run-foundation",
        help="run the foundation stages of a full profile through object completion",
    )
    _add_run_arguments(
        foundation_parser,
        default_config_name="full_reference_recovery",
        require_output=True,
    )
    foundation_parser.set_defaults(handler=_run_command, use_full_profile=True)

    full_parser = subparsers.add_parser(
        "run-full",
        help="run the complete object-to-scene grounding pipeline",
    )
    _add_run_arguments(full_parser, default_config_name="full_mock")
    full_parser.add_argument(
        "--preflight-report",
        type=Path,
        help="require an asset-checked report bound to these inputs and config",
    )
    full_parser.set_defaults(handler=_run_full_command)

    verify_parser = subparsers.add_parser("verify", help="verify a completed run")
    verify_parser.add_argument("run_root", type=Path)
    verify_parser.set_defaults(handler=_verify_command)

    verify_full_parser = subparsers.add_parser(
        "verify-full",
        help="verify a completed full-pipeline run",
    )
    verify_full_parser.add_argument("run_root", type=Path)
    verify_full_parser.set_defaults(handler=_verify_full_command)

    evaluation_parser = subparsers.add_parser(
        "evaluate-full",
        help="evaluate verified full runs with fixed-association OA/SG metrics",
    )
    evaluation_parser.add_argument("ground_truth", type=Path)
    evaluation_parser.add_argument("run_roots", type=Path, nargs="+")
    evaluation_parser.add_argument("--evaluation-config", type=Path)
    evaluation_parser.add_argument("--visibility-support", type=Path)
    evaluation_parser.add_argument("--output", type=Path, required=True)
    evaluation_parser.set_defaults(handler=_evaluate_full_command)

    verify_evaluation_parser = subparsers.add_parser(
        "verify-evaluation",
        help="verify a completed OA/SG evaluation artifact graph",
    )
    verify_evaluation_parser.add_argument("evaluation_root", type=Path)
    verify_evaluation_parser.set_defaults(handler=_verify_evaluation_command)

    preflight_parser = subparsers.add_parser(
        "preflight-pilot",
        help="fail fast before a bounded real-backend pilot",
    )
    preflight_parser.add_argument("sequence", type=Path)
    preflight_parser.add_argument("queries", type=Path)
    preflight_parser.add_argument("--config-name", default="full_real_pilot")
    preflight_parser.add_argument("--config-dir", type=Path)
    preflight_parser.add_argument("--run-root", type=Path, required=True)
    preflight_parser.add_argument("--require-timestamps", action="store_true")
    preflight_parser.add_argument("--allow-mock", action="store_true")
    preflight_parser.add_argument("--check-backend-assets", action="store_true")
    preflight_parser.add_argument("--report", type=Path)
    preflight_parser.set_defaults(handler=_preflight_pilot_command)

    verify_pilot_parser = subparsers.add_parser(
        "verify-pilot",
        help="enforce real-pilot acceptance after full-run verification",
    )
    verify_pilot_parser.add_argument("run_root", type=Path)
    verify_pilot_parser.add_argument("--allow-mock", action="store_true")
    verify_pilot_parser.add_argument(
        "--min-grounded-observations",
        type=int,
        default=3,
    )
    verify_pilot_parser.add_argument("--report", type=Path)
    verify_pilot_parser.set_defaults(handler=_verify_pilot_command)

    visualize_parser = subparsers.add_parser(
        "visualize-run",
        help="render Scene Decomposition and MASt3R diagnostics post-hoc",
    )
    visualize_parser.add_argument("run_root", type=Path)
    visualize_parser.add_argument("--output", type=Path)
    visualize_parser.add_argument(
        "--stage",
        choices=("all", "scene", "decomposition", "correspondence"),
        default="all",
    )
    visualize_parser.add_argument("--frame", action="append")
    visualize_parser.add_argument("--track", action="append")
    visualize_parser.add_argument("--max-matches", type=int, default=200)
    visualize_parser.set_defaults(handler=_visualize_run_command)

    video_parser = subparsers.add_parser(
        "export-scene-video",
        help="encode verified scene-composition frames as an H.264 MP4",
    )
    video_parser.add_argument("visualization_root", type=Path)
    video_parser.add_argument("--output", type=Path)
    video_parser.add_argument(
        "--fps",
        type=float,
        default=4.0,
        help="fixed playback FPS for the debug video (not capture FPS)",
    )
    video_parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    video_parser.add_argument("--ffprobe-bin", default="ffprobe")
    video_parser.add_argument("--overwrite", action="store_true")
    video_parser.set_defaults(handler=_export_scene_video_command)

    replay_parser = subparsers.add_parser(
        "replay-grounding",
        help="recompute grounding and composition from persisted correspondences",
    )
    replay_parser.add_argument("source_root", type=Path)
    replay_parser.add_argument("--output", type=Path, required=True)
    replay_parser.add_argument("--config-name", default="full_real_pilot")
    replay_parser.add_argument("--config-dir", type=Path)
    replay_parser.set_defaults(handler=_replay_grounding_command)

    resume_parser = subparsers.add_parser(
        "resume-full",
        help="continue correspondence grounding from a verified foundation run",
    )
    resume_parser.add_argument("run_root", type=Path)
    resume_parser.add_argument("--config-name", default="full_real_pilot")
    resume_parser.add_argument("--config-dir", type=Path)
    resume_parser.set_defaults(handler=_resume_full_command)
    return parser


def main() -> None:
    args = _parser().parse_args()
    handler = cast(Any, args.handler)
    raise SystemExit(handler(args))


if __name__ == "__main__":
    main()
