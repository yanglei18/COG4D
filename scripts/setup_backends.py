"""Prepare Multi-Object model repositories without touching existing checkouts."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "configs/multi-object/backends.json"


def git(folder, *args):
    return subprocess.check_output(
        ["git", "-C", str(folder), *args], text=True
    ).strip()


def check(folder, name, pin):
    if not (folder / ".git").exists() or git(folder, "rev-parse", "HEAD") != pin["revision"]:
        raise ValueError(f"Expected {name} at {pin['revision']} in {folder}")
    if name in ("mast3r", "dinov2") and git(folder, "status", "--porcelain"):
        raise ValueError(f"Expected a clean checkout in {folder}")
    if name == "mast3r":
        for path in ("dust3r", "dust3r/croco"):
            child = folder / path
            expected = git(child.parent, "rev-parse", "HEAD:" + child.name)
            if not (child / ".git").exists() or git(child, "rev-parse", "HEAD") != expected:
                raise ValueError(f"Initialize the pinned submodule at {child}")
    for path, digest in pin.get("files", {}).items():
        source = folder / path
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected file content in {source}")


def prepare(folder, name, pin):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        tmp = Path(work)
        git(tmp, "init", "-q")
        git(tmp, "remote", "add", "origin", f"https://github.com/{pin['repo']}.git")
        git(tmp, "fetch", "--depth=1", "origin", pin["revision"])
        git(tmp, "checkout", "-q", "--detach", pin["revision"])
        if name == "mast3r":
            git(tmp, "submodule", "update", "--init", "--recursive")
        if name in ("sam3", "sam-3d-objects", "MoGe"):
            patch = ROOT / "patches" / name / "multi-object.patch"
            git(tmp, "apply", "--whitespace=nowarn", str(patch))
        check(tmp, name, pin)
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        tmp.rename(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for name, pin in json.loads(PINS.read_bytes()).items():
        folder = args.weights / "dinov2/repo" if name == "dinov2" else args.backends / name
        try:
            if folder.exists() or args.check_only:
                check(folder, name, pin)
            else:
                prepare(folder, name, pin)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"{name}: {exc}\nUse a fresh directory or check the existing files.\n")
        print(f"{name} {pin['revision'][:12]} OK", flush=True)


if __name__ == "__main__":
    main()
