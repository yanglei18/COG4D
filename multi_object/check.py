"""Verify the exact Multi-Object sources used in a run, without installing models."""

import argparse
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
WORKERS = HERE / "workers"

# The published tree contains only these parts of the full worker snapshot.
REQUIRED = (
    "build_renderer.py",
    "goal22_20261215/package/cog4d-0.1.0-py3-none-any.whl",
    "goal39_20261216/testfast/fast.py",
    "goal44_20261216/synthetic/render.cpp",
    "goal49_20261216/align/align.py",
    "goal49_20261216/visibility",
    "goal50_20261216/evaluation/score.py",
    "goal50_20261216/frozen.json",
    "goal50_20261216/lineage/edges.json",
    "round3/seven.json",
    "round3/source_map",
    "round3/src/cog4d/correspondence",
    "round3/src/cog4d/decomposition",
    "round3/src/cog4d/grounding",
)


def verify_local(here: Path, code: Path) -> None:
    shape = here / "workers/goal46_20261216/shape"
    if not shape.is_dir():
        raise ValueError(f"Missing renderer output directory: {shape}")
    for name in REQUIRED:
        entry = code / name
        for source in entry.rglob("*") if entry.is_dir() else (entry,):
            if source.is_dir():
                continue
            local = here / "workers" / source.relative_to(code)
            if local.read_bytes() != source.read_bytes():
                raise ValueError(f"Source differs from the frozen worker: {local}")
    for name, target in (("build_renderer.py", "build_renderer.py"),
                         ("frames.json", "round3/seven.json")):
        if (here / name).read_bytes() != (code / target).read_bytes():
            raise ValueError(f"Invalid public entry: {here / name}")
    for name in ("benchmark/evaluate.py", "benchmark/report.py", "scripts/run_multi_object.sh"):
        path = here.parent / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty: {path}")


def check(root: Path, inputs: Path | None) -> None:
    # Load the same stdlib-only extractor as the launcher, even before pip install.
    bundle = runpy.run_path(str(HERE.parent / "src/cog4d/runtime/g49_bundle.py"))
    code = bundle["extract"](root)
    verify_local(HERE, code)

    command = [sys.executable, "-B", str(code / "check.py")]
    if inputs is not None:
        # Keep the existing --inputs contract, which checks the local renderer too.
        for name in ("draw.so", "draw.sha256"):
            rel = Path("goal46_20261216/shape") / name
            shutil.copyfile(WORKERS / rel, code / rel)
        command.extend(["--inputs", str(inputs.resolve())])
    subprocess.run(command, cwd=code, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, help="Check camera 1 RGB and the local renderer"
    )
    parser.add_argument(
        "--extract", type=Path, help="Keep the full source in a new directory"
    )
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or later with assertions enabled.")
    try:
        if args.extract is None:
            with TemporaryDirectory() as tmp:
                check(Path(tmp) / "snapshot", args.inputs)
        else:
            check(args.extract.resolve(), args.inputs)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
