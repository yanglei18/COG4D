"""Recompute Multi-Object G49-A statistics from published object-frame scores.

This does not run inference, fit alignments or evaluate geometry. Original OA
uses the full surface. Diagnostic OA uses stronger alignment and visibility
filtering. Both use the same SG scores. All scores are fractions.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
RUNS = ("r1", "r2")
MODES = ("original", "diagnostic", "sg")
FIELDS = ("precision", "recall", "fscore")
COLUMNS = ["sequence", "track", "object", "frame", "failed"] + [
    f"{mode}_{field}" for mode in MODES for field in FIELDS[:2]
]
KEY_HASH = "d9cbe47f4f0d33e2dd4acf62106eebdb5841a18de47d124c58ea3156429e7407"
LOCK = {
    "reference": "653352a519bb04aa181a90aad78f93be12a8a92d34df5b649b2a576dd8a574ea",
    "frozen": "507d53e7cf1e687ad15c8a46b1bde3cae4bb6ce01a0158b7888e0d53256dbdcf",
    "script": "867fe8446c63932f64e4a5cc0951555efb16c8244c645e3faf915d28a0b95a25",
    "protocol": dict(oa_threshold_m=0.01, sg_threshold_m=0.03, surface_sample_count=10000,
                     alignment_sample_count=4096, alignment_max_iterations=50,
                     alignment_tolerance=1e-7, alignment_trim_fraction=0.9,
                     nn_chunk_size=1024, random_seed=0, protocol_id="aaai_mo_rh_oa1_sg3_v2"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(p, r):
    check(all(type(x) in (float, int) and 0 <= x <= 1 for x in (p, r)), "Invalid score")
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def validate(data, run):
    check(run in RUNS and data["run"] == run, "Unexpected repeat")
    check(all(data[k] == v for k, v in LOCK.items()), "Protocol or evaluator mismatch")
    for key in ("source", "alignment", "scores_sha256"):
        check(re.fullmatch("[a-f0-9]{64}", data[key]), f"Invalid {key}")
    rows = data["rows"]
    check(data["columns"] == COLUMNS and len(rows) == 1939, "Invalid schema or count")
    keys = json.dumps([row[:4] for row in rows], separators=(",", ":")).encode()
    check(sha(keys) == KEY_HASH, "Expected the 1,939 frozen keys in evaluation order")
    for row in rows:
        check(len(row) == len(COLUMNS) and type(row[4]) is bool, "Invalid record")
        check(not row[4] or not any(row[5:9]), "Failed OA must score zero")
        for i in (5, 7, 9):
            metrics(row[i], row[i + 1])


def export(path, digest):
    raw = path.read_bytes()
    check(sha(raw) == digest, "Source scores SHA-256 mismatch")
    source = json.loads(raw)
    run = source["run"]
    data = {k: source[k] for k in (*LOCK, "run", "source", "alignment")}
    data.update(scores_sha256=digest, columns=COLUMNS)
    rows = []
    for r in source["rows"]:
        row = [r["s"], r["u"], r["oid"], r["i"], "failure" in r]
        for mode in MODES:
            p, recall, f = (r[mode][k] for k in FIELDS)
            check(metrics(p, recall)[2] == f, "Inconsistent frame F-score")
            row.extend((p, recall))
        check(r.get("failure") != "missing_prediction" or not any(row[5:]), "Missing pose must score zero")
        rows.append(row)
    validate(dict(data, rows=rows), run)
    # Keep one observation per line and preserve the full precision of each float.
    lines = ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
    header = json.dumps(data, indent=2)[:-2]
    content = (header + ',\n  "rows": [\n' + lines + "\n]}\n").encode()
    target = ROOT / f"{run}.json"
    target.write_bytes(content)
    target.with_suffix(".sha256").write_bytes(f"{sha(content)}  {target.name}\n".encode())


def load(run):
    path = ROOT / f"{run}.json"
    blob = path.read_bytes()
    check(path.with_suffix(".sha256").read_text().split() == [sha(blob), path.name],
          f"Checksum mismatch for {path.name}")
    data = json.loads(blob)
    validate(data, run)
    return data


def average(rows):
    return tuple(map(fmean, zip(*rows)))


def aggregate(rows):
    # Average frames per object, objects per sequence, then the seven sequences.
    # Counts are additive. Never derive macro F from macro precision and recall.
    tracks = defaultdict(list)
    for s, _, obj, _, failed, p, r, dp, dr, sp, sr in rows:
        tracks[s, obj].append((1, failed, *metrics(p, r), *metrics(dp, dr), *metrics(sp, sr)))

    def combine(group):
        return (sum(x[0] for x in group), sum(x[1] for x in group),
                *average(x[2:] for x in group))

    result = {key: combine(group) for key, group in tracks.items()}
    scenes = defaultdict(list)
    for (s, _), values in result.items():
        scenes[s].append(values)
    overall = []
    for s, group in scenes.items():
        result[s, "ALL"] = combine(group)
        overall.append(result[s, "ALL"])
    result["ALL", "ALL"] = combine(overall)
    return result


def report(runs, all_groups):
    check(len(set(runs)) == len(runs), "Repeated run label")
    groups = [aggregate(load(run)["rows"]) for run in runs]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["sequence", "object", "stat", "n", "failed"] +
                 [f"{mode}_{f}" for mode in ("original_OA", "diagnostic_OA", "SG") for f in FIELDS])
    for key in sorted(groups[0]):
        if not all_groups and key != ("ALL", "ALL"):
            continue
        values = [g[key] for g in groups]
        for run, scores in zip(runs, values):
            out.writerow([*key, run, *scores])
        if len(runs) == len(RUNS):
            for stat, fn in (("mean", fmean), ("sample_sd", stdev)):
                out.writerow([*key, stat, values[0][0], *map(fn, zip(*(v[1:] for v in values)))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", choices=RUNS, nargs="+", default=RUNS, help="Both runs required for sample SD")
    parser.add_argument("--all-groups", action="store_true", help="Include sequence and object rows")
    parser.add_argument("--export", type=Path, help="Maintainers only: compact a verified scores.json")
    parser.add_argument("--sha256", help="Expected SHA-256 of the source scores.json")
    args = parser.parse_args()
    try:
        if args.export:
            export(args.export, args.sha256)
        else:
            report(args.runs, args.all_groups)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
