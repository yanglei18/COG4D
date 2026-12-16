"""Resume post-completion stages from an independent, verified foundation tree."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from cog4d.cli import _with_full_output, load_full_config
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.runtime.foundation_resume import resume_full_from_foundation
from cog4d.runtime.verify import verify_run
from cog4d.visualization.artifacts import load_visualization_source


def stage(src, dst):
    dst.mkdir(exist_ok=False)
    links = 0
    linked_bytes = 0
    files = [src / name for name in (
        "run_manifest.json", "run_complete.json", "scene_decomposition.json",
        "geometry_manifest.json", "track_manifest.json", "completion_manifest.json",
    )]
    for name in ("inputs", "decomposition", "objects", "background"):
        folder = src / name
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Expected a real foundation directory: {folder}")
        for path in folder.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Unexpected symbolic link: {path}")
            if path.is_file():
                files.append(path)
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid foundation file: {path}")
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in {".npy", ".ply"}:
            # These are immutable inputs. No cross-device copy fallback.
            os.link(path, target)
            links += 1
            linked_bytes += path.stat().st_size
        elif path.suffix == ".json" and path.stat().st_size <= 64 << 20:
            shutil.copyfile(path, target)
        else:
            raise ValueError(f"Unexpected foundation file: {path}")
    return {"linked_files": links, "linked_bytes": linked_bytes}


def prepare(src, dst, config):
    if config.pose_initialization.source == "sam3d_stage1_per_observation":
        raise ValueError("This entry point does not run SAM3D pose inference")
    receipt = stage(src, dst)
    source = load_visualization_source(dst, stage="scene")
    if not source.completion or not source.run_manifest.counts.completion_successes:
        raise ValueError("No completed canonical objects to reuse")
    recovered = any(
        c.accepted and c.reason_code == "matching_support_fallback"
        for d in source.tracks.reference_decisions for c in d.candidates
    )
    if recovered and not config.foundation.pipeline.reference_fallback:
        raise ValueError("Selected references require reference_fallback")
    receipt.update(
        source=str(src), sequence=source.sequence.sequence_id,
        source_config_hash=source.run_manifest.config_hash,
        source_run_manifest_sha256=sha256_file(dst / "run_manifest.json"),
        source_completion_sha256=sha256_file(dst / "completion_manifest.json"),
        counts=source.run_manifest.counts.to_dict(),
        recovered_references=recovered,
        mode="verified_foundation_reuse",
        matching=config.matching.name,
    )
    print(json.dumps(receipt), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--config-name", default="full_reference_recovery")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    src = args.source.resolve(strict=True)
    dst = args.output.resolve()
    if args.output.is_symlink() or dst.exists() or dst.is_relative_to(src):
        raise ValueError("Use a fresh output path outside the source")
    cfg = _with_full_output(
        load_full_config(args.config_name, args.config_dir.resolve()), dst
    )
    parent = next(p for p in dst.parents if p.is_dir())
    if parent.stat().st_dev != src.stat().st_dev:
        raise ValueError("Destination must be on the same filesystem as source")
    if args.dry_run:
        with TemporaryDirectory(dir=parent, prefix=".foundation_check_") as tmp:
            root = Path(tmp) / "run"
            prepare(src, root, cfg)
            report = verify_run(root, require_complete=True)
            print(json.dumps(report.to_dict()), flush=True)
            if not report.ok:
                raise RuntimeError(report.errors)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    receipt = prepare(src, dst, cfg)
    atomic_write_json(dst / "foundation_reuse.json", receipt)
    # This verifies the full staged graph before reconstructing any runtime object.
    result = resume_full_from_foundation(run_root=dst, config=cfg)
    if not result.verification.ok or not (dst / "full_run_complete.json").is_file():
        raise RuntimeError("Missing full-run verification or terminal marker")
    print(json.dumps(result.verification.to_dict()), flush=True)


if __name__ == "__main__":
    main()
