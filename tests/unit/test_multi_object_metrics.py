"""Exercise evaluation summaries using the packaged reference as a test fixture."""

import hashlib
import json
import tarfile
from pathlib import Path

import pytest

from cog4d.runtime import g49_metrics


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    with tarfile.open(Path(g49_metrics.__file__).with_name("g49-a.tar.gz")) as tar:
        for name in (
            "benchmark/report.py",
            "benchmark/r1.json",
            "benchmark/r2.json",
            "benchmark/r1.sha256",
            "benchmark/r2.sha256",
            "multi_object/goal50_20261216/frozen.json",
            "multi_object/goal50_20261216/evaluation/score.py",
        ):
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            member = tar.extractfile(name)
            assert member is not None
            with member:
                path.write_bytes(member.read())
    return tmp_path


def _fixture(root: Path, name: str) -> Path:
    # Recreate the public scorer's raw schema for unit testing only.
    record = json.loads((root / "benchmark" / f"{name}.json").read_bytes())
    run = root / f"repeat-{name}"
    evaluation = run / "evaluation"
    evaluation.mkdir(parents=True)
    code = root / "multi_object/goal50_20261216"

    def digest(file: Path) -> str:
        return hashlib.sha256(file.read_bytes()).hexdigest()

    (run / "fixed_R.json").write_text(json.dumps({"run": run.name}))
    (evaluation / "align.json").write_text("{}")
    rows = []
    for s, u, oid, i, failed, *scores in record["rows"]:
        assert not failed
        row = dict(s=s, u=u, oid=oid, i=i)
        for mode, j in zip(("original", "diagnostic", "sg"), (0, 2, 4), strict=True):
            p, r = scores[j : j + 2]
            row[mode] = dict(
                precision=p, recall=r, fscore=2 * p * r / (p + r) if p + r else 0
            )
        rows.append(row)
    data = dict(
        rows=rows,
        run=run.name,
        reference=record["reference"],
        protocol=record["protocol"],
        script=digest(code / "evaluation/score.py"),
        frozen=digest(code / "frozen.json"),
        source=digest(run / "fixed_R.json"),
        alignment=digest(evaluation / "align.json"),
    )
    path = evaluation / "scores.json"
    path.write_text(json.dumps(data))
    return path


def test_reference_statistics(bundle: Path) -> None:
    scores = [_fixture(bundle, run) for run in ("r1", "r2")]
    out = bundle / "summary.json"
    result = g49_metrics.summarize(scores, out)
    assert json.loads(out.read_bytes()) == result
    assert result["mean"] == pytest.approx(
        dict(
            original_OA=0.8207607364667363,
            diagnostic_OA=0.8980517966353584,
            SG=0.9037585989325188,
        )
    )
    assert result["sample_sd"] == pytest.approx(
        dict(
            original_OA=3.4289018239727006e-05,
            diagnostic_OA=2.131643871954324e-05,
            SG=0.0005583029072242326,
        )
    )
    assert result["historical"]["mean"] == result["mean"]
    assert not any(result["delta_from_historical_mean"].values())
    for run in result["runs"]:
        assert run["n"] == 1939 and run["failed"] == 0
        assert len(run["sequences"]) == 7
    with pytest.raises(ValueError, match="distinct"):
        g49_metrics.summarize(scores[:1] * 2, out)


def test_alignment_failure_preserves_sg(bundle: Path) -> None:
    path = _fixture(bundle, "r1")
    data = json.loads(path.read_bytes())
    row = data["rows"][0]
    row["failure"] = "OA_alignment_failed: singular"
    row["original"] = row["diagnostic"] = dict(precision=0, recall=0, fscore=0)
    path.write_text(json.dumps(data))
    result = g49_metrics.summarize([path], bundle / "summary.json")
    assert result["sample_sd"] is None
    assert result["runs"][0]["failed"] == 1
    assert result["mean"]["SG"] == result["historical"]["runs"][0]["SG"]
    assert (
        result["mean"]["original_OA"] < result["historical"]["runs"][0]["original_OA"]
    )
    row["failure"] = "missing_prediction"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Missing predictions"):
        g49_metrics.summarize([path], bundle / "summary.json")


@pytest.mark.parametrize("error", ["script", "order", "F-score", "source"])
def test_corrupt_results(bundle: Path, error: str) -> None:
    path = _fixture(bundle, "r1")
    data = json.loads(path.read_bytes())
    if error == "order":
        data["rows"].reverse()
    elif error == "F-score":
        data["rows"][0]["sg"]["fscore"] = 0
    else:
        data[error] = "0" * 64
    path.write_text(json.dumps(data))
    out = bundle / "summary.json"
    with pytest.raises(ValueError, match="SHA-256" if error == "source" else error):
        g49_metrics.summarize([path], out)
    assert not out.exists()
