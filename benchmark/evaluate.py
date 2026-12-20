"""Score saved Multi-Object predictions using the evaluation data and sensor files."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import report

CODE = Path(__file__).resolve().parents[1] / "multi_object" / "workers"
SCORER = CODE / "goal50_20261216/evaluation/score.py"
GT = "goal23_20261215/paired/COG4D-Multi-Object-pseudoGT-v0.1/A"
MASKS = "goal23_20261215/MaskExport/masks"
REPLAY = "goal05_20261215/reference"
DEPTH = "goal18_20261215/depth"


def inputs(predictions, resources, sensor, listing):
    """Check manifests and their linked files before loading any scoring code."""
    counts = Counter()
    roots = dict(predictions=predictions, resources=resources, sensor=sensor, code=CODE)

    def file(group, root, rel, digest=None):
        base = roots[root]
        path = (base / rel).resolve()
        report.check(path.is_relative_to(base), f"Invalid {root} path: {rel}")
        if listing:
            print(f"{root}/{rel}")
        report.check(path.is_file() and path.stat().st_size, f"Missing or empty: {root}/{rel}")
        if digest:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            report.check(actual == digest, f"Checksum mismatch: {root}/{rel}")
        counts[group] += 1
        return path

    def read(root, rel, digest=None):
        return json.loads(file("metadata", root, rel, digest).read_bytes())

    cfg = read("code", "goal50_20261216/frozen.json")
    report.check(cfg["protocol"] == report.LOCK["protocol"] and cfg["reference_sha256"] == report.LOCK["reference"],
                 "Incompatible evaluation protocol")
    keys = json.dumps(sorted(cfg["held_out"]), separators=(",", ":")).encode()
    report.check(report.sha(keys) == report.KEY_HASH, "Incompatible object-frame keys")
    pins = cfg["files"]
    file("code", "code", SCORER.relative_to(CODE))
    for rel in ("goal39_20261216/testfast/fast.py", "goal49_20261216/align/align.py",
                "goal49_20261216/visibility/run.py", "goal49_20261216/visibility/zbuffer_visibility.py"):
        file("code", "code", rel, pins[rel])
    raster = "goal46_20261216/shape/draw.so"
    local_digest = file("code", "code", raster[:-3]+".sha256").read_text().strip()
    report.check(len(local_digest) == 64, "Invalid renderer build receipt")
    file("code", "code", raster, local_digest)
    if local_digest != pins[raster]:
        print("Local renderer differs from the original binary. SHA-256", local_digest, file=sys.stderr)
    wheel, = (CODE / "goal22_20261215/package").glob("*.whl")
    file("code", "code", wheel.relative_to(CODE),
         "f195c08b0fbc5d21aece9c87433c2ff13a60ad8f1de85232eeb813fc110a4070")
    scenes = dict(cfg["config"]["seq"])
    fixed = read("predictions", "fixed_R.json")
    report.check(fixed["stage"] == "G43+guided_to_fixed_R", "Expected final fixed_R predictions")
    tracks = set()
    for row in fixed["rows"]:
        key = row["s"], row["u"]
        report.check(row["s"] in scenes and key not in tracks, "Unexpected or duplicate track")
        tracks.add(key)
        file("mesh", "predictions", row["path"], row["mesh"])
        frames = {int(i) for i in row["poses"]}
        report.check(len(frames) == len(row["poses"]) and frames <= set(range(scenes[row["s"]])),
                     "Invalid frame numbers")
    lock = read("predictions", f"{DEPTH}/lock.json")["scenes"]
    for scene in scenes:
        file("static", "predictions", f"{DEPTH}/{scene}.npz", lock[scene]["hash"])

    gt = read("resources", f"{GT}/gt_manifest.json", report.LOCK["reference"])
    for seq in gt["sequences"]:
        refs = [seq["static_anchor"]]
        refs.extend(o["point_cloud"] for obj in seq["objects"] for o in obj["observations"])
        for ref in refs:
            file("cloud", "resources", f"{GT}/{ref['path']}", ref["sha256"])
    rig = "goal49_20261216/rig/rig.json"
    hybrid = "goal49_20261216/reference/hybrid.json"
    read("resources", rig, pins[rig])
    catalog = read("resources", f"{MASKS}/index.json", pins[f"{MASKS}/index.json"])
    views = {(r["scene"], r["frame"], r["oid"]): r["views"] for r in catalog["observations"]}
    replay = {s: read("resources", f"{REPLAY}/replay/{s}.json")["frames"] for s in scenes}
    for row in read("resources", hybrid, pins[hybrid])["rows"]:
        s, i, j = row["s"], row["i"], row["j"]
        stem = f"{REPLAY}/run{6 + j % 4}/{s}/{i:05d}"
        frame = replay[s][i]
        report.check(frame["i"] == i and frame["source"], f"Invalid camera replay: {stem}")
        file("camera", "resources", stem + ".npz", frame["source"])
        scale = json.loads(file("scale", "resources", stem + ".json").read_bytes())["scale01"]
        report.check(scale > 0, f"Invalid scale: {stem}")
        if len(row["oid"]) > 1:
            for c in range(4):
                file("depth", "sensor", f"{s}/unpacked/unpack_cam_{c}_sync/depth/{i:05d}.png",
                     row["depths"][c])
            for obj in row["oid"]:
                cameras = views[s, i, obj]
                report.check(len(cameras) == 4, "Expected four mask views")
                for camera in cameras:
                    if camera["pixels"]:
                        file("mask", "resources", f"{MASKS}/{camera['path']}", camera["sha256"])
    report.check(counts["cloud"] == 1946 and counts["camera"] == 991 and counts["depth"] == 2756,
                 "Unexpected Multi-Object reference counts")
    return counts


def evaluate(predictions, resources, sensor):
    # The frozen module resolves inputs relative to its own file. Keep user data
    # separate from executable code and never copy evaluation data into the repo.
    out = predictions / "evaluation"
    report.check(not out.exists(), "Use predictions without an existing evaluation directory")
    multiprocessing.set_start_method("fork")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        entry = root / SCORER.relative_to(CODE)
        entry.parent.mkdir(parents=True)
        shutil.copyfile(SCORER, entry)
        for base, paths in (
            (CODE, ("goal50_20261216/frozen.json", "goal22_20261215/package",
                    "goal39_20261216/testfast", "goal46_20261216/shape",
                    "goal49_20261216/align", "goal49_20261216/visibility")),
            (resources, (GT, MASKS, REPLAY, "goal49_20261216/rig", "goal49_20261216/reference")),
        ):
            for rel in paths:
                target = root / rel
                target.parent.mkdir(exist_ok=True, parents=True)
                target.symlink_to(base / rel)
        spec = importlib.util.spec_from_file_location("g49_scorer", entry)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.sensor = sensor
        module.score(predictions)

    scores = json.loads((out / "scores.json").read_bytes())
    report.check(scores["script"] == report.sha(SCORER.read_bytes()), "Evaluator mismatch")
    report.check(scores["protocol"] == report.LOCK["protocol"] and
                 scores["reference"] == report.LOCK["reference"], "Score protocol mismatch")
    rows = [[r["s"], r["u"], r["oid"], r["i"], "failure" in r,
             *(r[m][f] for m in report.MODES for f in report.FIELDS[:2])] for r in scores["rows"]]
    keys = json.dumps([r[:4] for r in rows], separators=(",", ":")).encode()
    report.check(report.sha(keys) == report.KEY_HASH, "Unexpected scoring order")
    n, failed, *values = report.aggregate(rows)["ALL", "ALL"]
    print(json.dumps(dict(n=n, failed=failed, original_OA=values[2],
                          diagnostic_OA=values[5], SG=values[8])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument("--sensor", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true", help="Verify files without scoring")
    parser.add_argument("--list", action="store_true", help="Print relative input paths and check only")
    args = parser.parse_args()
    paths = (args.predictions.resolve(), args.resources.resolve(), args.sensor.resolve())
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ without optimization")
    try:
        counts = inputs(*paths, args.list)
        print(json.dumps(counts), file=sys.stderr)
        if not (args.check_only or args.list):
            evaluate(*paths)
    except (KeyError, OSError, TypeError, ValueError, ImportError) as exc:
        parser.error(str(exc))
