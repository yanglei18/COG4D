"""CLI adapter for fully configured server-run profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from cog4d.runtime.server_profile import load_server_profile


def run_command(args: argparse.Namespace) -> int:
    """Resolve one profile and either inspect or execute it."""

    from cog4d.cli import load_full_config

    profile = load_server_profile(args.profile, config_dir=args.config_dir)
    config = load_full_config(profile.method_config, args.config_dir)
    output_root = args.output or profile.output_root()
    request = profile.request(
        config=config,
        output_root=output_root,
        config_dir=args.config_dir,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "resolved",
                    "profile": profile.profile_name,
                    "method_config": profile.method_config,
                    "frames_dir": str(profile.frames_dir),
                    "output_root": str(output_root),
                    "sequence_id": profile.sequence_id,
                    "camera_id": profile.camera_id,
                    "prompt_kind": profile.prompt.kind,
                    "prompt_value": profile.prompt.value,
                    "num_frames": profile.num_frames,
                },
                sort_keys=True,
            )
        )
        return 0

    from cog4d.runtime.end_to_end import run_end_to_end
    from cog4d.runtime.end_to_end_progress import configure_progress_logging

    configure_progress_logging()
    result = run_end_to_end(request)
    print(json.dumps(result.to_dict(), sort_keys=True))
    return 0


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the path-free server profile command."""

    parser = cast(
        argparse.ArgumentParser,
        subparsers.add_parser(
            "run-server-profile",
            help="run a fully configured server dataset/profile",
        ),
    )
    parser.add_argument("profile")
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve and print the profile without touching model assets",
    )
    parser.set_defaults(handler=run_command)
    return parser


__all__ = ["add_parser", "run_command"]
