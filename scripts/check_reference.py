"""Check Multi-Object evaluation data and sensor files before starting a GPU run."""

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "multi_object/workers/goal50_20261216"
GT = "goal23_20261215/paired/COG4D-Multi-Object-pseudoGT-v0.1/A"
MASKS = "goal23_20261215/MaskExport/masks"
REPLAY = "goal05_20261215/reference"


def check(resources, sensor):
    pins = json.loads((DRIVER / "frozen.json").read_bytes())

    def file(base, rel, expected=None):
        path = (base / rel).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError(f"Missing or invalid path: {rel}")
        if expected:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"SHA-256 mismatch: {rel}")
        return path

    def catalog(name):
        return json.loads(file(resources, name, pins["files"][name]).read_bytes())

    gt = file(resources, f"{GT}/gt_manifest.json", pins["reference_sha256"])
    catalog("goal49_20261216/rig/rig.json")
    layout = catalog("goal49_20261216/reference/hybrid.json")
    masks = catalog(f"{MASKS}/index.json")
    views = {(r["scene"], r["frame"], r["oid"]): r["views"] for r in masks["observations"]}
    clouds = cameras = depths = 0
    for scene in json.loads(gt.read_bytes())["sequences"]:
        refs = [scene["static_anchor"]]
        refs.extend(obs["point_cloud"] for obj in scene["objects"] for obs in obj["observations"])
        for ref in refs:
            file(resources, f"{GT}/{ref['path']}", ref["sha256"])
            clouds += 1
    replay = {}
    for row in layout["rows"]:
        s, i = row["s"], row["i"]
        if s not in replay:
            meta = file(resources, f"{REPLAY}/replay/{s}.json")
            replay[s] = json.loads(meta.read_bytes())["frames"]
        frame = replay[s][i]
        stem = f"{REPLAY}/run{6 + row['j'] % 4}/{s}/{i:05d}"
        if frame["i"] != i or not frame["source"]:
            raise ValueError(f"Invalid camera replay: {stem}")
        file(resources, stem + ".npz", frame["source"])
        if not json.loads(file(resources, stem + ".json").read_bytes())["scale01"] > 0:
            raise ValueError(f"Invalid scale: {stem}")
        cameras += 1
        if len(row["oid"]) > 1:
            for c in range(4):
                file(sensor, f"{s}/unpacked/unpack_cam_{c}_sync/depth/{i:05d}.png", row["depths"][c])
                depths += 1
            for obj in row["oid"]:
                selection = views[s, i, obj]
                if len(selection) != 4:
                    raise ValueError(f"Incomplete mask views at {s}/{i}")
                for cam in selection:
                    if cam["pixels"]:
                        file(resources, f"{MASKS}/{cam['path']}", cam["sha256"])
    if (clouds, cameras, depths) != (1946, 991, 2756):
        raise ValueError("Incomplete Multi-Object evaluation data")
    print(f"Verified {clouds} clouds, {cameras} camera records and {depths} depth PNGs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    work = Path(os.environ.get("WORK") or Path.home() / "cog4d-run")
    parser.add_argument("--resources", type=Path,
                        default=os.environ.get("EVAL_DATA") or os.environ.get("REFERENCE_A")
                        or work / "multi-object-eval")
    parser.add_argument("--sensor", default=os.environ.get("SENSOR"), type=Path,
                        required=not os.environ.get("SENSOR"), help="Multi-Object root (default: SENSOR)")
    args = parser.parse_args()
    try:
        check(args.resources.resolve(), args.sensor.resolve())
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(1, f"Evaluation data check failed: {exc}\n")
