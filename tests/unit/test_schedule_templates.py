"""Check launcher generation against disposable copies of the frozen drivers."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from cog4d.runtime import g49_bundle, g49_parallel, g49_schedule
from cog4d.runtime import multi_object_spec as spec


def test_queue_matches_frozen_workload(tmp_path: Path) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    driver = code / g49_bundle.DRIVER
    cfg = json.loads((driver / "frozen.json").read_bytes())
    assert tuple(cfg["repeats"]) == spec.TRIALS
    assert set(dict(cfg["config"]["seq"])) == set(spec.SCENES)
    edges = json.loads((driver / "lineage/edges.json").read_bytes())
    assert [row["slot"] for row in edges] == list(spec.MATCH_SLOTS)
    for edge in edges:
        assert Path(edge["matched"]).parts[0] == spec.match_stage(edge["slot"])
    with pytest.raises(ValueError, match="Unknown match slot"):
        spec.match_stage(len(edges))
    bridge = (driver / "bridge/run.sh").read_text()
    raw_slots = tuple(
        slot
        for line in bridge.splitlines() if line.startswith('lane "$')
        for slot in line.split(">")[0].split()[2:]
    )
    assert raw_slots == spec.RAW_MATCH_SLOTS

    # Read the original case table without running a GPU worker.
    profiles = {}
    for line in (driver / "raw/start.sh").read_text().splitlines():
        if ") version=" in line:
            names, fields = line.strip().split(") ", 1)
            values = dict(item.split("=") for item in fields.replace(";", " ").split())
            for scene in names.split("|"):
                profiles[scene] = (values["tag"], values["version"], values["profile"])
    assert profiles == spec.PROFILES

    manifest = g49_schedule.install(code, "0,1,2,3,4,5,6,7", 1)
    staged = driver / "multi_object_spec.py"
    assert manifest[str(staged.relative_to(code))] == g49_bundle.digest(staged)
    # Match the sandbox import path. No installed CLI, inherited PYTHONPATH
    # or repository modules are available to the standalone queue.
    subprocess.run(
        [sys.executable, "-ESB", str(driver / "g49_parallel.py"), "--help"],
        cwd=tmp_path, capture_output=True, check=True,
    )


def test_swapped_pair_preserves_unrelated_arguments(tmp_path: Path) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    driver = code / g49_bundle.DRIVER
    comment = '# GPU0 GPU1 "$t" 0 1 bottle 0 book 1 retry 0\n'
    with (driver / "run_after.sh").open("a") as stream:
        stream.write(comment)
    g49_schedule.install(code, "1,0", 3)
    after = (driver / "parallel_after.sh").read_text()
    assert after.endswith(comment)
    assert 'base/parallel_retry.sh "$t" retry 1\n' in after
    assert 'bridge/parallel.sh "$t" 1 0\n' in after
    assert 'lineage/parallel.sh "$t" 1 0\n' in after
    assert 'stamp pi3 gpu "$g6/geometry" 1 pi3' in after
    assert 'stamp mono gpu "$g6/geometry" 0 moge' in after


@pytest.mark.parametrize(
    "script, marker, replacement, error",
    [
        ("run_after.sh", "book 1;", "book 10;", "found 0"),
        ("run_after.sh", "pro7(){", "pro7(){\npro7(){", "found 2"),
        ("geometry/match.sh", 'for scene in "$@"; do', "while true; do", "found 0"),
    ],
)
def test_reject_template_drift_before_writing_launchers(
    tmp_path: Path, script: str, marker: str, replacement: str, error: str
) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    driver = code / g49_bundle.DRIVER
    template = driver / script
    template.write_text(template.read_text().replace(marker, replacement))
    with pytest.raises(ValueError, match=error):
        g49_schedule.install(code, "3,2,1,0", 1)
    assert not (code / "parallel_predict.sh").exists()
    assert not (driver / "g49_parallel.py").exists()


@pytest.mark.parametrize("count", [0, 5, 7])
def test_resume_verified_front_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    g49_schedule.install(code, "3,2,1,0")
    original = (code / "parallel_predict.sh").read_text()
    completed = g49_parallel.SCENES[:count]
    command = g49_schedule.resume_command(code, "r2", completed)
    script = command[2]
    assert command == ["bash", "-c", script, "parallel_predict.sh", "r2"]
    subprocess.run(["bash", "-n", "-c", script], check=True)
    assert f"[[ -d {g49_bundle.DRIVER}/$trial ]]" in script
    assert 'mkdir "$trial"' not in script
    assert "check.py --inputs" in script
    assert script.endswith(original[original.index("bash parallel_after.sh") :])
    assert (code / "parallel_predict.sh").read_text() == original
    if completed == g49_parallel.SCENES:
        assert "g49_parallel.py" not in script
        return

    # Exercise the generated scheduler arguments with a CPU-only stub worker.
    line = next(line for line in script.splitlines() if "g49_parallel.py" in line)
    assert "--gpus 3,2,1,0" in line and "--jobs 2" in line
    monkeypatch.chdir(tmp_path)
    (tmp_path / "r2").mkdir()
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/start.sh").write_text('mkdir "$1/$4"\n')
    monkeypatch.setattr(sys, "argv", shlex.split(line.replace('"$trial"', "r2"))[2:])
    monkeypatch.setattr(g49_parallel, "_available", lambda: 160 * g49_parallel.GIB)
    assert g49_parallel.main() == 0
    assert {p.name for p in (tmp_path / "r2").iterdir()} == set(
        g49_parallel.SCENES[count:]
    )


def test_reject_unknown_resume_scene(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown completed"):
        g49_schedule.resume_command(tmp_path, "r1", ("ball; exit 0",))


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("failure", ["", "native", "mask", "depth18-pi3x"])
def test_eight_device_dependencies(tmp_path: Path, early: bool, failure: str) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    driver = code / g49_bundle.DRIVER
    g49_schedule.install(code, "7,6,5,4,3,2,1,0", 1)
    text = (driver / "parallel_after.sh").read_text()
    assert 'stamp pi3 gpu "$g6/geometry" 5 pi3' in text
    assert 'stamp mono gpu "$g6/geometry" 4 moge' in text
    # Exercise real shell joins, substituting the individual expensive commands.
    functions = text[text.index("paired(){"):text.index("g6=")]
    body = text[text.index("stamp init init"):text.index("cpu(){")]
    stub = """
set -e
awk(){ echo "$mem"; }
sleep(){ :; }
sha256sum(){ echo hash; }
stamp(){
  echo "$1 $3" >> steps
  if [[ $1 == "$fail" ]]; then return 17; fi
}
"""
    script = f"mem={200000000 if early else 0}\nfail={failure}\n" + stub + functions + body
    result = subprocess.run(["bash", "-c", script], cwd=tmp_path)
    lines = (tmp_path / "steps").read_text().splitlines()
    steps = [x.split()[0] for x in lines]
    assert len(steps) == len(set(steps))
    if failure:
        assert result.returncode == 17
        assert failure in steps and "retry" not in steps
        if failure == "mask":
            assert "pre" not in steps
        return
    assert result.returncode == 0
    assert steps[0] == "init" and steps[-1] == "retry"
    assert ("mask base/parallel_mask.sh" in lines) is early
    assert (steps.index("native-prep") < steps.index("completion-shards")) is early
    for step in ("shape", "mask"):
        assert steps.index("matches7") < steps.index(step) < steps.index("pre")
        assert steps.index("matches8") < steps.index(step)
    for step in ("depth18-moge", "depth18-pi3x"):
        for source in ("native-prep", "depth6-pi3x", "depth6-moge"):
            assert steps.index(source) < steps.index(step)


def test_parallel_masks_join_all_workers(tmp_path: Path) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    original = (code / g49_bundle.DRIVER / "base/run.sh").read_text()
    text = g49_schedule._mask_script(original)
    body = text[text.index("    pids=()"):text.index("    ;;", text.index("    pids=()"))]
    stub = """
set -eo pipefail
P=worker
worker(){
  if [[ $5 == base/* ]]; then
    echo "$5" >> jobs
    [[ $5 != base/mask_spin ]]
  fi
}
"""
    result = subprocess.run(["bash", "-c", stub + body], cwd=tmp_path)
    assert result.returncode == 1
    assert sorted((tmp_path / "jobs").read_text().splitlines()) == [
        "base/mask_multi_obj", "base/mask_pan", "base/mask_spin",
    ]
