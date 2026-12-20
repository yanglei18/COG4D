"""Verify the frozen source, wheel (optional) and published Multi-Object scores."""

import argparse
import csv
import gzip
import hashlib
import json
import runpy
import zipfile
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/multi-object/8-gpu"
RUNTIME_UPDATES = {
    f"cog4d/runtime/{module}.py" for module in
    ("g49", "g49_bundle", "g49_match", "g49_outputs", "g49_parallel", "g49_projection", "g49_resume",
     "g49_scenes", "g49_schedule", "multi_object_spec", "reconstruct")
}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def check_bytes(data, expected, name):
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch: {name}")


def verify_sources(wheel, *, update_runtime_pins=False):
    frozen = json.loads((RESULTS / "run.json").read_bytes())
    for name, expected in frozen["sha256"].items():
        parent = ROOT / "configs/multi-object" if name == "weights.json" else RESULTS
        check_bytes((parent / name).read_bytes(), expected, name)
    files = json.loads((RESULTS / "source.json").read_bytes())["files"]
    # Keep the historical source record immutable. Only these launcher files
    # have separate release pins. Workers and numerical code keep the originals.
    pins = ROOT / "configs/multi-object/runtime-updates.json"
    updates = json.loads(pins.read_bytes())
    require(updates["base"] == frozen["sha256"]["source.json"], "Unexpected source baseline")
    if update_runtime_pins:
        require(set(updates["files"]) <= RUNTIME_UPDATES, "Unexpected runtime updates")
        updates["files"] = {
            name: hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
            for name in sorted(RUNTIME_UPDATES)
        }
    require(set(updates["files"]) == RUNTIME_UPDATES, "Unexpected runtime updates")
    files.update(updates["files"])
    for name, expected in files.items():
        check_bytes((ROOT / "src" / name).read_bytes(), expected, name)
    archive = ROOT / "src/cog4d/runtime/g49-a.tar.gz"
    check_bytes(gzip.decompress(archive.read_bytes()), frozen["profile_manifest"]["archive"], archive)
    if wheel:
        with zipfile.ZipFile(wheel) as package:
            names = {n for n in package.namelist() if n.startswith("cog4d/")}
            require(names == set(files), "Unexpected package file list")
            for name, expected in files.items():
                check_bytes(package.read(name), expected, name)
    print(f"Verified {len(files)} package files including {len(RUNTIME_UPDATES)} runtime updates and the frozen worker archive.")
    return updates


def checked_groups(report, folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    for key in ("reference", "protocol"):
        require(summary[key] == report["LOCK"][key], f"Unexpected {key}")
    driver = ROOT / "multi_object/workers/goal50_20261216"
    for name, rel in (("frozen", "frozen.json"), ("script", "evaluation/score.py")):
        check_bytes((driver / rel).read_bytes(), summary[name], rel)
    rows = json.loads((folder / "rows.json").read_bytes())
    keys = json.dumps([r[:4] for r in rows], separators=(",", ":")).encode()
    check_bytes(keys, report["KEY_HASH"], "ordered object-frame keys")
    require(len(rows) == 1939 and all(r[4] is False for r in rows), "Unexpected count or failure")
    groups = report["aggregate"](rows)
    labels = ["original_OA", "diagnostic_OA", "SG"]
    run, = summary["runs"]
    for (scene, obj), values in groups.items():
        if obj != "ALL":
            continue
        entry = run if scene == "ALL" else run["sequences"][scene]
        require(values[:2] == (entry["n"], entry["failed"]), scene)
        for label, value in zip(labels, values[4::3]):
            require(isclose(value, entry[label], abs_tol=1e-12), f"{scene} {label}")
            if scene == "ALL":
                require(isclose(value, summary["mean"][label], abs_tol=1e-12), label)
    return groups


def verify_scores():
    report = runpy.run_path(str(ROOT / "benchmark/report.py"))
    groups = checked_groups(report, RESULTS)
    historical = [report["aggregate"](report["load"](run)["rows"]) for run in report["RUNS"]]
    modes = ["OA", "OA_visible", "SG"]
    seen = set()
    with (RESULTS / "comparison.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            group = row["scene"], row["object"]
            index = 2 + 3 * modes.index(row["mode"]) + report["FIELDS"].index(row["metric"])
            require((group, index) not in seen, "Duplicate comparison")
            seen.add((group, index))
            a, b = (h[group][index] for h in historical)
            f = groups[group][index]
            for key, value in (("r1", a), ("r2", b), ("baseline", (a+b)/2),
                               ("fresh", f), ("delta", f-(a+b)/2)):
                require(isclose(float(row[key]), value, abs_tol=1e-12), f"{key} {group}")
    require(len(seen) == 207, "Incomplete comparison table")
    oa, visible, sg = groups["ALL", "ALL"][4::3]
    print(f"7 sequences, 15 objects, {groups['ALL', 'ALL'][0]} observations, {len(seen)} comparisons.")
    print(f"Eight GPUs: Full OA {oa:.5f}   Diagnostic OA {visible:.5f}   SG {sg:.5f}")
    folder = RESULTS.parent / "clean-install"
    for name, digest in {
        "rows.json": "250561fc74caa786756e6f298c51c81623a4d6d5ca4a1f61c0fab3a91cf34e19",
        "summary.json": "a39663ed02708d425e467b61aa990d8163a8e71b7f9c4a8067b9d2f438c7bd59",
    }.items():
        check_bytes((folder / name).read_bytes(), digest, name)
    public = checked_groups(report, folder)
    oa, visible, sg = public["ALL", "ALL"][4::3]
    print(f"Clean install: Full OA {oa:.5f}   Diagnostic OA {visible:.5f}   SG {sg:.5f}")

    folder = RESULTS.parent / "compact"
    record = (folder / "run.json").read_bytes()
    check_bytes(record, "1d4eb8bc34e931b0408671ad618708f15e1aa5c864aba702b2e0b6e4ddd66b1f", "compact/run.json")
    for name, digest in json.loads(record)["sha256"].items():
        check_bytes((folder / name).read_bytes(), digest, name)
    compact = checked_groups(report, folder)
    oa, visible, sg = compact["ALL", "ALL"][4::3]
    print(f"Compact run: Full OA {oa:.5f}   Diagnostic OA {visible:.5f}   SG {sg:.5f}")


def main(wheel=None, *, update_runtime_pins=False):
    updates = verify_sources(wheel, update_runtime_pins=update_runtime_pins)
    verify_scores()
    if update_runtime_pins:
        # Write only after checking all immutable files and the recorded scores.
        pins = ROOT / "configs/multi-object/runtime-updates.json"
        text = json.dumps(updates, indent=2) + "\n"
        if pins.read_text() != text:
            temp = pins.with_suffix(".tmp")
            with temp.open("x") as stream:
                stream.write(text)
            temp.replace(pins)
            print(f"Updated {pins.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Also compare wheel payload with the measured run")
    parser.add_argument(
        "--update-runtime-pins", action="store_true",
        help="Update hashes for reviewed launcher changes after verifying frozen inputs and results.",
    )
    args = parser.parse_args()
    main(args.wheel, update_runtime_pins=args.update_runtime_pins)
