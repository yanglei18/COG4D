"""CLI surface for the unified COG4D image-and-prompt workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast


def run_command(args: argparse.Namespace) -> int:
    """Load the selected config and invoke the authoritative Python runner."""

    from cog4d.cli import load_full_config
    from cog4d.runtime.end_to_end import EndToEndRequest, run_end_to_end
    from cog4d.runtime.end_to_end_progress import configure_progress_logging

    configure_progress_logging()
    config = load_full_config(args.config_name, args.config_dir)
    request = EndToEndRequest(
        frames_dir=args.frames_dir,
        output_root=args.output_root,
        sequence_id=args.sequence_id,
        config=config,
        config_name=args.config_name,
        config_dir=args.config_dir,
        camera_id=args.camera_id,
        frames_spec=args.frames_spec,
        input_fps=args.input_fps,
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
        require_timestamps=not args.allow_missing_timestamps,
        allow_mock=args.allow_mock,
        min_grounded_observations=args.min_grounded_observations,
        video_fps=args.video_fps,
        max_matches=args.max_matches,
        visualization_workers=args.visualization_workers,
        visualization_stage=args.visualization_stage,
        defer_backend_asset_checks=args.defer_backend_asset_checks,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=args.ffprobe_bin,
    )
    result = run_end_to_end(request)
    print(json.dumps(result.to_dict(), sort_keys=True))
    return 0


def _add_prompt_arguments(
    parser: argparse.ArgumentParser, *, profiles: bool = False
) -> None:
    prompt = parser.add_mutually_exclusive_group(required=True)
    if profiles:
        prompt.add_argument(
            "--profile",
            choices=("g49-a",),
            help="use the seven frozen Multi-Object prompts and policies",
        )
    prompt.add_argument("--queries-spec", type=Path)
    prompt.add_argument("--text")
    prompt.add_argument(
        "--box",
        nargs=4,
        type=float,
        metavar=("X0", "Y0", "X1", "Y1"),
    )
    prompt.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register ``run-end-to-end`` without importing model backends."""

    parser = cast(
        argparse.ArgumentParser,
        subparsers.add_parser(
            "run-end-to-end",
            help="run frames + prompt through COG4D and export an MP4",
        ),
    )
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument("--camera-id", default="camera_0")
    parser.add_argument("--config-name", default="full_real_pilot")
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--frames-spec", type=Path)
    parser.add_argument(
        "--input-fps",
        type=float,
        help="source capture FPS used to timestamp selected input frames",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--num-frames", "--max-frames", type=int)
    parser.add_argument("--seed-frame-id")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--track-token", default="object_0")
    _add_prompt_arguments(parser)
    parser.add_argument("--allow-missing-timestamps", action="store_true")
    parser.add_argument("--allow-mock", action="store_true")
    parser.add_argument("--min-grounded-observations", type=int, default=3)
    parser.add_argument(
        "--video-fps",
        type=float,
        default=4.0,
        help="debug MP4 playback FPS; independent of --input-fps",
    )
    parser.add_argument("--max-matches", type=int, default=200)
    parser.add_argument("--visualization-workers", type=int, default=4)
    parser.add_argument(
        "--visualization-stage",
        choices=("all", "scene"),
        default="all",
        help=(
            "render all diagnostic panels or only scene-composition frames "
            "needed by the final MP4"
        ),
    )
    parser.add_argument(
        "--defer-backend-asset-checks",
        action="store_true",
        help=(
            "skip duplicate fail-fast backend construction during preflight; "
            "the real backends still validate assets when inference starts"
        ),
    )
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--ffprobe-bin", default="ffprobe")
    parser.set_defaults(handler=run_command)
    return parser


__all__ = ["add_parser", "run_command"]
