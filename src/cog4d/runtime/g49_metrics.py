"""Validate fresh G49-A evaluator outputs and compare with the published repeats."""

import hashlib
import json
import runpy
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

Record = dict[str, Any]
_METRICS = ("original_OA", "diagnostic_OA", "SG")
# The public distribution updates the data paths and renderer receipt.
# Its evaluator and manifest digests differ from the historical report pins.
_SCRIPT = "564bfb84d4302a3c2b5959d29e26d9157a666700dd0f01cb543c86ee8eb67ce4"
_FROZEN = "733094564154edd967e2814b4468b0b7320ce30fa2a1b4a0687127d3d8bccf6c"
_REPORT = "3637643cffef8186113500b160b64475ead0fc778426038c9963b7b2193a15b2"
_HISTORY = {
    "r1": "12a2d0f2a7bd2dc9ed8acfd9f5d3d695602996ecccb78cbb4ba9731c3d79a210",
    "r2": "c0324640a751faecf488354db7c35f5db1da76b0c53ea05f5058ebb38c4bfb51",
}


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def _aggregate(rows: list[list[Any]], report: Record) -> Record:
    # The frozen aggregator averages per-frame harmonic means within each
    # object, then objects within each sequence, then the seven sequences.
    groups = report["aggregate"](rows)
    scenes = sorted(s for s, obj in groups if obj == "ALL" and s != "ALL")
    if len(scenes) != 7 or len(groups) != 15 + 7 + 1:
        raise ValueError("Expected seven sequences and fifteen objects")

    def summary(scene: str) -> Record:
        n, failed, *values = groups[scene, "ALL"]
        return {
            "n": n,
            "failed": failed,
            **dict(zip(_METRICS, values[2::3], strict=True)),
        }

    return {**summary("ALL"), "sequences": {s: summary(s) for s in scenes}}


def _fresh(path: Path, report: Record) -> Record:
    blob = path.read_bytes()
    data = json.loads(blob)
    pins = {
        "script": _SCRIPT,
        "frozen": _FROZEN,
        "protocol": report["LOCK"]["protocol"],
        "reference": report["LOCK"]["reference"],
    }
    for key, expected in pins.items():
        if data.get(key) != expected:
            raise ValueError(f"{path}: mismatched {key}")
    if data["run"] != path.parent.parent.name:
        raise ValueError(f"{path}: unexpected repeat name")
    _verify(path.parent / "align.json", data["alignment"])
    _verify(path.parent.parent / "fixed_R.json", data["source"])
    rows = []
    for record in data["rows"]:
        row = [record[k] for k in ("s", "u", "oid", "i")]
        row.append("failure" in record)
        for mode in report["MODES"]:
            precision, recall, fscore = (record[mode][k] for k in report["FIELDS"])
            if (
                type(fscore) not in (float, int)
                or report["metrics"](precision, recall)[2] != fscore
            ):
                raise ValueError(f"{path}: inconsistent {mode} frame F-score")
            row.extend((precision, recall))
        if row[4] and any(row[5:9]):
            raise ValueError("Failed OA must score zero")
        if record.get("failure") == "missing_prediction" and any(row[9:]):
            raise ValueError("Missing predictions must score zero")
        rows.append(row)
    keys = json.dumps([row[:4] for row in rows], separators=(",", ":")).encode()
    if len(rows) != 1939 or report["sha"](keys) != report["KEY_HASH"]:
        raise ValueError("Expected 1,939 frozen object-frame keys in evaluation order")
    return {
        "run": data["run"],
        "scores_sha256": report["sha"](blob),
        "source": data["source"],
        "alignment": data["alignment"],
        **_aggregate(rows, report),
    }


def _stats(runs: list[Record]) -> Record:
    values = {k: [r[k] for r in runs] for k in _METRICS}
    return {
        "runs": runs,
        "mean": {k: fmean(v) for k, v in values.items()},
        "sample_sd": (
            {k: stdev(v) for k, v in values.items()} if len(runs) > 1 else None
        ),
    }


def summarize(
    scores: list[Path], output: Path, *, bundle_root: Path | None = None
) -> Record:
    """Write one JSON report. A single repeat has no defined sample SD."""
    if not scores or len(set(p.resolve() for p in scores)) != len(scores):
        raise ValueError("Expected distinct evaluator outputs")
    benchmark = (bundle_root or output.parent) / "benchmark"
    script = benchmark / "report.py"
    _verify(script, _REPORT)
    report = runpy.run_path(str(script))
    runs = [_fresh(p, report) for p in scores]
    if len({r["run"] for r in runs}) != len(runs):
        raise ValueError("Repeated run label")
    current = _stats(runs)
    history = []
    for name, digest in _HISTORY.items():
        _verify(benchmark / f"{name}.json", digest)
        published = report["load"](name)
        history.append(
            {
                "run": name,
                "scores_sha256": published["scores_sha256"],
                **_aggregate(published["rows"], report),
            }
        )
    reference = _stats(history)
    result = {
        "protocol": report["LOCK"]["protocol"],
        "reference": report["LOCK"]["reference"],
        "script": _SCRIPT,
        "frozen": _FROZEN,
        **current,
        "historical": {
            "script": report["LOCK"]["script"],
            "frozen": report["LOCK"]["frozen"],
            **reference,
        },
        "delta_from_historical_mean": {
            m: current["mean"][m] - reference["mean"][m] for m in _METRICS
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result
