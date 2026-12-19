"""Prepare canonical input manifests for a dataset of RGB directories."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Any, cast

from cog4d.input_prep import prepare_inputs


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string")
    return value


def _relative(value: object) -> Path:
    text = _text(value)
    path = Path(text)
    if PureWindowsPath(text).anchor or "\\" in text or ".." in path.parts:
        raise ValueError(f"Expected a confined relative path: {text}")
    return path


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("Expected a number")
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def prepare_dataset(data_root: Path, output_root: Path, spec: Path) -> dict[str, int]:
    """Validate all sequences before publishing any output. Return frame counts."""
    config = json.loads(spec.read_text(encoding="utf-8"))
    fields = {"camera_id", "fps", "threshold", "frames_dir", "sequences"}
    if not isinstance(config, dict) or set(config) != fields:
        raise ValueError(f"Expected dataset fields: {sorted(fields)}")
    camera = _text(config["camera_id"])
    fps = _number(config["fps"])
    threshold = _number(config["threshold"])
    if fps <= 0 or not 0 <= threshold <= 1:
        raise ValueError("Expected positive fps and threshold in [0, 1]")
    relative = _relative(config["frames_dir"])
    rows = config["sequences"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty sequences list")

    root = data_root.expanduser().resolve(strict=True)
    output = output_root.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    ids: set[str] = set()
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        prompts = staging / "prompts.json"
        for row in rows:
            required = {"name", "sequence_id", "queries"}
            if not isinstance(row, dict) or set(row) not in (
                required,
                required | {"frames"},
            ):
                raise ValueError(
                    "Expected name, sequence_id, queries and optional frames"
                )
            name = _text(row["name"])
            identifier = _text(row["sequence_id"])
            if _relative(name).parts != (name,) or name in counts or identifier in ids:
                raise ValueError(
                    "Expected unique sequence IDs and single directory names"
                )
            ids.add(identifier)
            destination = output / name
            if (
                destination.is_symlink()
                or destination.exists()
                and (not destination.is_dir() or any(destination.iterdir()))
            ):
                raise ValueError(f"Expected absent or empty output: {destination}")
            source = (root / name / relative).resolve()
            if not source.is_relative_to(root) or any(
                not p.resolve().is_relative_to(root) for p in source.iterdir()
            ):
                raise ValueError(f"RGB path outside dataset: {source}")
            queries = row["queries"]
            if not isinstance(queries, list) or not queries:
                raise ValueError("Expected a nonempty queries list")
            prompts.write_text(
                json.dumps(
                    [
                        q
                        if isinstance(q, dict)
                        else {"kind": "text", "text": _text(q), "track_token": q}
                        for q in queries
                    ]
                ),
                encoding="utf-8",
            )
            prepared = prepare_inputs(
                frames_dir=source,
                output_dir=staging / "inputs" / name,
                sequence_id=identifier,
                camera_id=camera,
                fps=fps,
                queries_spec=prompts,
                threshold=threshold,
            )
            count = len(prepared.sequence.frames)
            expected = row.get("frames", count)
            if type(expected) is not int or expected != count:
                raise ValueError(f"{name}: expected {expected} frames, found {count}")
            counts[name] = count
        for name in counts:
            (staging / "inputs" / name).replace(output / name)
    return counts


def run_command(args: argparse.Namespace) -> int:
    counts = prepare_dataset(args.data_root, args.output_root, args.spec)
    print(json.dumps(counts))
    return 0


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = cast(
        argparse.ArgumentParser,
        subparsers.add_parser(
            "prepare-dataset", help="prepare dataset input manifests"
        ),
    )
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--spec", type=Path, required=True)
    parser.set_defaults(handler=run_command)
    return parser
