"""Run object-complete reconstruction from an image directory or local video."""

import argparse
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

from cog4d.input_prep import PreparedInputs, prepare_inputs
from cog4d.io.artifacts import atomic_write_json
from cog4d.runtime.end_to_end_cli import _add_prompt_arguments
from cog4d.runtime.multi_object_spec import TRIAL_NUMBERS
from cog4d.video_input import decode_video


def _prepare(args: argparse.Namespace, source: Path, root: Path) -> PreparedInputs:
    sampling = {
        "start_index": args.start_index,
        "frame_stride": args.frame_stride,
        "num_frames": args.num_frames,
    }
    frames = source
    spec = None
    if source.is_file():
        frames = root / "frames"
        decoded = decode_video(source, frames, input_fps=args.input_fps, **sampling)
        spec = root / "frames.json"
        atomic_write_json(
            spec,
            [
                {"path": s.path.name, "frame_id": s.frame_id, "timestamp": s.timestamp}
                for s in decoded
            ],
        )
        sampling.clear()
    return prepare_inputs(
        frames_dir=frames,
        output_dir=root / "inputs",
        frames_spec=spec,
        fps=args.input_fps if spec is None else None,
        sequence_id=args.sequence_id,
        camera_id=args.camera_id,
        queries_spec=args.queries_spec,
        seed_frame_id=args.seed_frame_id,
        threshold=args.threshold,
        track_token=args.track_token,
        text=args.text,
        box=args.box,
        point=args.point,
        **sampling,
    )


def run_command(args: argparse.Namespace) -> int:
    if getattr(args, "profile", None) == "g49-a":
        from cog4d.runtime.g49 import run

        return run(args)
    if any(
        getattr(args, key, None)
        for key in (
            "backends",
            "weights",
            "weights_manifest",
            "main_env",
            "sam3d_env",
            "resources",
            "trials",
            "gpus",
            "mast3r_batch_size",
            "first_trial",
            "check_only",
            "resume",
            "keep_intermediates",
        )
    ):
        raise ValueError("Multi-Object options require --profile g49-a")

    from cog4d.cli import _with_full_output, load_full_config
    from cog4d.pipeline.full import run_full

    source = args.source.expanduser().resolve(strict=True)
    root = args.output.expanduser().resolve()
    # Avoid discovering missing contour or nearest-neighbor support after GPU inference.
    try:
        import_module("cv2")
        import_module("scipy.spatial")
    except ImportError as error:
        raise RuntimeError(
            "Install the refinement extra to reconstruct a scene "
            "(python -m pip install 'cog4d[refinement]')"
        ) from error
    config = _with_full_output(
        load_full_config(args.config_name, args.config_dir), root
    )
    config = replace(
        config,
        grounding=replace(
            config.grounding,
            selection_algorithm="direct_completion_scene_v1",
            max_iterations=args.max_iterations,
            scale_mode="shared",
        ),
        composition=replace(
            config.composition, materialize_scene_frames=args.materialize
        ),
    )
    root.mkdir(parents=True, exist_ok=False)
    prepared = _prepare(args, source, root)
    result = run_full(
        sequence=prepared.sequence,
        queries=prepared.queries,
        config=config,
        output_root=root,
        input_base_dir=prepared.sequence_path.parent,
    )
    n = len(result.scene.frames)
    sources = {
        t.track_uid: t for t in result.foundation.decomposition.track_manifest.tracks
    }
    grounded_queries = {sources[t.track_uid].query_id for t in result.scene.tracks}
    tracks = [
        {
            "track_uid": track.track_uid,
            "query_id": sources[track.track_uid].query_id,
            "track_token": sources[track.track_uid].track_token,
            "observations": len(track.trajectory.observations),
            "coverage": len(track.trajectory.observations) / n,
            "frame_ids": [o.frame_id for o in track.trajectory.observations],
            "mesh": track.canonical_mesh.artifact.path,
            "shared_scale": track.shared_scale,
        }
        for track in result.scene.tracks
    ]
    exports = result.full_run_manifest.scene_exports_manifest
    report = {
        "status": result.verification.status,
        "verification": result.verification.to_dict(),
        "output_root": str(root),
        "config_name": args.config_name,
        "selection_algorithm": config.grounding.selection_algorithm,
        "max_iterations": config.grounding.max_iterations,
        "sequence_id": prepared.sequence.sequence_id,
        "frame_count": n,
        "query_count": len(prepared.queries.queries),
        "track_count": len(tracks),
        "queries_without_pose": [
            query.query_id
            for query in prepared.queries.queries
            if query.query_id not in grounded_queries
        ],
        "grounding_failures": [
            outcome.to_dict()
            for outcome in result.grounding.outcomes
            if outcome.status == "failed"
        ],
        "tracks": tracks,
        "full_scene": result.full_run_manifest.full_scene_manifest.path,
        "full_run_manifest": "full_run_manifest.json",
        "scene_exports": None if exports is None else exports.path,
    }
    atomic_write_json(root / "reconstruction.json", report)
    print(json.dumps(report, sort_keys=True))
    return 0 if result.verification.ok else 1


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "reconstruct", help="reconstruct a scene from images or a local video"
    )
    parser.add_argument("source", type=Path, metavar="SOURCE")
    parser.add_argument("output", type=Path, metavar="OUTPUT", help="new run directory")
    parser.add_argument(
        "--config-name", default="full_pi3_area", choices=("full_pi3_area", "full_mock")
    )
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--sequence-id", default="sequence")
    parser.add_argument("--camera-id", default="camera_0")
    parser.add_argument("--input-fps", type=float, help="source FPS before sampling")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--num-frames", type=int)
    parser.add_argument("--seed-frame-id")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=32,
        help="sparse solver limit, with early stopping (use 8 for frozen comparisons)",
    )
    parser.add_argument("--track-token", default="object_0")
    parser.add_argument(
        "--materialize", action="store_true", help="export scene point clouds per frame"
    )
    _add_prompt_arguments(parser, profiles=True)
    group = parser.add_argument_group("Multi-Object (--profile g49-a)")
    group.add_argument(
        "--backends", type=Path, help="directory of upstream model repositories"
    )
    group.add_argument("--weights", type=Path, help="checkpoint directory")
    group.add_argument("--weights-manifest", type=Path, help="expected model SHA-256 map")
    group.add_argument("--main-env", type=Path, help="main Python environment prefix")
    group.add_argument(
        "--sam3d-env", type=Path, help="SAM 3D Python environment prefix"
    )
    group.add_argument(
        "--resources", type=Path, help="reference A resources, only for scoring"
    )
    group.add_argument(
        "--trials", type=int, choices=TRIAL_NUMBERS, help="fresh RGB runs (default 1)"
    )
    group.add_argument(
        "--gpus",
        help="Multi-Object GPU pairs, e.g. 0,1,2,3,4,5,6,7 (default frozen 0,1)",
    )
    group.add_argument(
        "--mast3r-batch-size",
        type=int,
        choices=range(1, 33),
        metavar="N",
        help="Enable resident MASt3R with --gpus. Use 1 for reproduction. "
        "Larger forward batches (2-32) can change correspondences.",
    )
    group.add_argument(
        "--first-trial",
        type=int,
        choices=TRIAL_NUMBERS,
        help="first fresh repeat label in a new output directory (default 1)",
    )
    group.add_argument("--resume", action="store_true", help="resume the same Multi-Object run")
    group.add_argument(
        "--keep-intermediates", action="store_true",
        help="keep the Multi-Object worker tree and intermediate files for debugging",
    )
    group.add_argument(
        "--check-only",
        action="store_true",
        help="check code, RGB and runtime without inference",
    )
    parser.set_defaults(handler=run_command)
