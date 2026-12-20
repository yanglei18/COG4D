"""Validate the frozen release on CPU, optionally including all cam1 RGB files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
DRIVER = ROOT / "goal50_20261216"

def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256: {path}")

def verify(inputs):
    for manifest, base in [(ROOT / "sources.sha256", ROOT),
                           (DRIVER / "drivers.sha256", DRIVER),
                           (DRIVER / "base/pins.sha256", ROOT)]:
        for row in manifest.read_text().splitlines():
            digest, name = row.split("  ", 1)
            check(base / name, digest)
    policy = ROOT / "goal19_20261215/package"
    with zipfile.ZipFile(next(policy.glob("*.whl"))) as wheel:
        for name in wheel.namelist():
            if name.startswith("cog4d/") and name.endswith(".py"):
                target = policy / "installed" / name
            elif "/share/cog4d/configs/" in name:
                target = policy / "installed/share" / name.split("/share/")[1]
            else:
                continue
            if target.read_bytes() != wheel.read(name):
                raise ValueError(f"Policy file differs from its wheel: {name}")
    subprocess.run([sys.executable, "-B", "lineage/downstream.py", ".", "check-code"],
                   cwd=DRIVER, check=True)
    cfg = json.loads((DRIVER / "frozen.json").read_bytes())
    meta = json.loads((ROOT / "round3/seven.json").read_bytes())["scenes"]
    scenes = dict(cfg["config"]["seq"])
    if set(scenes) != set(meta) or len(scenes) != 7 or sum(scenes.values()) != 991:
        raise ValueError("Unexpected input sequence list")
    if inputs:
        raster = ROOT / "goal46_20261216/shape/draw.so"
        check(raster, raster.with_suffix(".sha256").read_text().strip())
    for name, n in scenes.items():
        hashes = meta[name]["input_rgb_hashes"]
        if n != len(hashes) or meta[name]["frames"] != n or meta[name]["signal"] != "cam1":
            raise ValueError(f"Unexpected RGB inventory: {name}")
        if inputs:
            folder = inputs / name / "unpacked/unpack_cam_1_sync/color"
            for i, digest in enumerate(hashes):
                check(folder / f"{i:05d}.png", digest)
    print("Verified code and manifests for 7 sequences, 991 frames.")
    if inputs:
        print("Verified RGB bytes and local renderer.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Multi-Object sensor root")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or later with assertions enabled.")
    try:
        verify(args.inputs)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
