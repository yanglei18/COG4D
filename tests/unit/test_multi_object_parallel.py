"""Exercise the scheduler with a tiny Bash front end and simulated host memory."""

import json
import runpy
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import IO, Any

import pytest

from cog4d.runtime import g49_bundle, g49_match, g49_schedule
from cog4d.runtime import g49_parallel as scheduler


@pytest.mark.parametrize("gpus", ["", "0,1,2", "0,1,0,3", "10,1", "1,x", "0,-1"])
def test_invalid_gpu_pair(gpus: str) -> None:
    with pytest.raises(ValueError):
        scheduler._pairs(gpus)


def test_four_disjoint_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "raw").mkdir()
    trial = tmp_path / "r1"
    trial.mkdir()
    (tmp_path / "raw/start.sh").write_text(
        'set -eu\ntest "$1" = "$PWD/r1"\nmkdir "$1/$4"\necho "$2,$3" > "$1/$4/pair"\n'
    )
    monkeypatch.setattr(scheduler, "_available", lambda: 208 * scheduler.GIB)
    assert scheduler.run(trial, "0,1,2,3,4,5,6,7", 4) == 0
    assert {path.name for path in trial.iterdir()} == set(scheduler.SCENES)
    assert {
        (trial / scene / "pair").read_text().strip() for scene in scheduler.SCENES[:4]
    } == {"0,1", "2,3", "4,5", "6,7"}


def test_front_queue_uses_frozen_frame_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    monkeypatch.chdir(code / g49_bundle.DRIVER)
    trial = Path("r1")
    (trial / "round3").mkdir(parents=True)
    (trial / "round3/seven.json").write_text('{"scenes":{}}')
    canonical = scheduler.SCENES
    longest_first = (
        "spin",
        "ball",
        "pan",
        "box_spin",
        "pyriamid_spin",
        "multi_obj",
        "multi_obj_ball",
    )
    assert tuple(scheduler._front_queue(trial, (), 1)) == canonical
    for slots in (2, 4):
        assert tuple(scheduler._front_queue(trial, (), slots)) == longest_first
        resumed = scheduler._front_queue(trial, ("spin", "ball"), slots)
        assert tuple(resumed) == longest_first[2:]
    assert not scheduler._front_queue(trial, canonical, 4)
    assert scheduler.SCENES == canonical


def test_no_creation_or_low_memory_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scheduler, "_available", lambda: 63 * scheduler.GIB)
    with pytest.raises(ValueError, match="existing"):
        scheduler.run(tmp_path / "r1", "0,1", 1)
    with pytest.raises(RuntimeError, match="MemAvailable"):
        scheduler.run(tmp_path, "0,1", 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "jobs,initial,expected", [(4, 112, 2), (1, 240, 1), (4, 208, 4)]
)
def test_limits_and_live_pressure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jobs: int,
    initial: int,
    expected: int,
) -> None:
    launches: list[str] = []
    waves: list[int] = []
    memory = iter([initial, initial, 32])

    class Child:
        def __init__(self, command: list[str], *, start_new_session: bool) -> None:
            assert start_new_session
            launches.append(command[-1])

        def poll(self) -> int:
            return 0

    def tick(seconds: int) -> None:
        waves.append(len(launches) - sum(waves))

    monkeypatch.setattr(
        scheduler, "_available", lambda: next(memory, initial) * scheduler.GIB
    )
    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(time, "sleep", tick)
    assert scheduler.run(tmp_path, "0,1,2,3,4,5,6,7", jobs) == 0
    assert waves[0] == 1
    assert max(waves) == expected
    assert launches == list(scheduler.SCENES)


def test_failure_stops_other_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/start.sh").write_text(
        'if [[ "$4" == multi_obj_ball ]]; then exit 42; fi\n'
        'echo "$4" > "$1/sibling"\nexec sleep 60\n'
    )
    monkeypatch.setattr(scheduler, "_available", lambda: 160 * scheduler.GIB)
    assert scheduler.run(tmp_path, "0,1,2,3", 2) == 42
    assert (tmp_path / "sibling").read_text().strip() == "ball"


def test_preserve_frozen_sources_and_gates(tmp_path: Path) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    root = code / g49_bundle.DRIVER
    sealed = [
        code / "predict.sh",
        root / "run_after.sh",
        root / "lineage/run.sh",
        root / "bridge/run.sh",
    ]
    hashes = [g49_bundle.digest(f) for f in sealed]
    manifest = g49_schedule.install(code, "3,2,1,0,4,5,6,7")
    assert [g49_bundle.digest(f) for f in sealed] == hashes
    for name, digest in manifest.items():
        assert g49_bundle.digest(code / name) == digest
        if name.endswith(".sh"):
            subprocess.run(["bash", "-n", str(code / name)], check=True)
    front = (code / "parallel_predict.sh").read_text()
    assert "for gpu in 3 2 1 0 4 5 6 7;" in front and "--jobs 4" in front
    assert "check.py --inputs" in front and "predictions.done" in front
    after = (root / "parallel_after.sh").read_text()
    assert "sha256sum --quiet -c drivers.sha256" in after
    assert 'geometry/match.sh "$t" 3 multi_obj_ball' in after
    assert 'geometry/match.sh "$t" 2 box_spin' in after
    assert 'base/run.sh "$t" retry 1' in after
    assert 'lineage/parallel.sh "$t" 3 2' in after
    assert after.index("stamp g14-prepare") < after.index("--stage proposals")
    assert after.index("--stage proposals") < after.index("stamp g06-verify")
    assert after.index("stamp g14-verify") < after.index("stamp geometry")
    assert after.index('wait "$cpupid"') < after.index("--stage release-pairs") < after.index("stamp geometry")
    assert after.index("--stage anchors") < after.index("stamp anchor-verify")
    solve = (root / "lineage/parallel.sh").read_text()
    assert "step swap\nstep check\npair match direct\nstep path\nstep finish" in solve


def test_resident_launchers_keep_frozen_checks_and_slot_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    driver = code / g49_bundle.DRIVER
    monkeypatch.chdir(driver)
    original = [driver / "geometry/match.sh", driver / "lineage/downstream.py"]
    hashes = [g49_bundle.digest(p) for p in original]
    manifest = g49_schedule.install(code, "0,1,2,3,4,5,6,7", 1)
    assert [g49_bundle.digest(p) for p in original] == hashes
    for name, digest in manifest.items():
        assert g49_bundle.digest(code / name) == digest
        if name.endswith(".sh"):
            subprocess.run(["bash", "-n", str(code / name)], check=True)
    subprocess.run([sys.executable, "-B", "check.py"], cwd=code, check=True)
    after = (driver / "parallel_after.sh").read_text()
    assert after.count("bash geometry/parallel_match.sh") == 2
    assert "COG4D_MATCH_LANES=2 paired match7 match8" in after
    assert 'base/parallel_retry.sh "$t" retry 2' in after
    retry = (driver / "base/parallel_retry.sh").read_text()
    assert 'g49_match.py retry.py "retry$i" "$i"' in retry
    assert "COG4D_MATCH_BATCH=1" in retry
    match = (driver / "geometry/parallel_match.sh").read_text()
    assert "COG4D_MATCH_GPUS=0,2,4,6" in match
    assert "COG4D_MATCH_GPUS=1,3,5,7" in match
    assert "COG4D_MATCH_GPUS=0,1,2,3,4,5,6,7" in match
    assert 'g49_match.py "$V/resume_cpu/resume_existing.py"' in match
    assert "flock -n 8" in match and "sha256sum -c -" in match
    script = scheduler._commands("raw-match", tmp_path, "1", "3")[0][2]
    assert script == "lineage/parallel_downstream.py"
    run = runpy.run_path(script)["run"]
    run.__globals__["B"] = tmp_path
    demo = tmp_path / "go.sh"
    demo.write_text(
        'SAM4D_MAIN_PYTHON=echo\n"$SAM4D_MAIN_PYTHON" -B match.py "$1" "$2" '
        '"$3" "$COG4D_MATCH_BATCH" "$0" > invoked\n'
    )
    run(Path("go.sh"), "m1a", "3", "1")
    assert (
        (tmp_path / "invoked")
        .read_text()
        .endswith("g49_match.py match.py m1a 3 1 1 go.sh\n")
    )
    assert "g49_match" not in demo.read_text()


def test_history_holdout_keeps_verified_input_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    root = code / g49_bundle.DRIVER
    original = root / "bridge/build.py"
    digest = g49_bundle.digest(original)
    g49_schedule.install(code, "0,1,2,3,4,5,6,7", 1)
    assert g49_bundle.digest(original) == digest
    assert "bridge/parallel_build.py" in (root / "bridge/parallel.sh").read_text()
    trial = root / "r1"
    trial.mkdir()
    edges = json.loads((root / "lineage/edges.json").read_bytes())
    mesh = trial / "base.ply"
    mesh.write_bytes(b"initial")
    history = [
        dict(
            i=i,
            s=e["scene"],
            u=e["uid"],
            path=mesh.name,
            mesh=g49_bundle.digest(mesh),
            factor=1,
        )
        for i, e in enumerate(edges)
    ]
    (trial / "history.json").write_text(json.dumps(dict(rows=history)))
    sidecar = root / "bridge/parallel_build.py"
    monkeypatch.setattr(sys, "argv", [str(sidecar), str(trial)])
    monkeypatch.syspath_prepend(str(root / "lineage"))
    monkeypatch.delitem(sys.modules, "downstream", raising=False)
    script = runpy.run_path(str(sidecar))
    g35 = trial / script["g35"]
    g28 = trial / script["g28"]
    g35.mkdir(parents=True)
    g28.mkdir(parents=True)
    improved = g35 / "accepted.ply"
    improved.write_bytes(b"updated")
    rows = [
        dict(
            model=kind,
            s=history[i]["s"],
            u=history[i]["u"],
            mesh=history[i]["mesh"],
            changed=True,
            reason="accepted",
            file=improved.name,
            hash=g49_bundle.digest(improved),
        )
        for kind, ids in (("history", [1, 2]), ("bridge", [1, 2, 13, 15]))
        for i in ids
    ]
    choice = dict(eligible=True, file=improved.name, hash=g49_bundle.digest(improved))
    (g28 / improved.name).write_bytes(improved.read_bytes())
    (g28 / "replay.json").write_text(
        json.dumps(
            dict(
                rows=[
                    dict(
                        s=history[9]["s"],
                        u=history[9]["u"],
                        arms=dict(independent_front=choice),
                    )
                ]
            )
        )
    )

    def merge() -> None:
        (g35 / "mesh.json").write_text(json.dumps(dict(rows=rows)))
        script["merge"]()

    rejected = dict(changed=False, reason="no consistent improvement on holdout")
    rows[2].update(rejected)
    with pytest.raises(ValueError, match="unavailable: bridge"):
        merge()
    rows[2].update(changed=True, reason="accepted")
    rows[0].update(changed=False, reason="outside domain")
    with pytest.raises(ValueError, match="unavailable: history"):
        merge()
    rows[0].update(rejected, mesh="wrong")
    with pytest.raises(ValueError, match="unavailable: history"):
        merge()
    rows[0].update(mesh=history[1]["mesh"])
    mesh.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        merge()
    mesh.write_bytes(b"initial")
    merge()
    result = json.loads((g35 / "refit.json").read_bytes())["rows"]
    assert len(result) == 21
    assert result[1]["path"] == mesh.name and result[1]["mesh"] == history[1]["mesh"]
    assert all(result[i]["mesh"] == choice["hash"] for i in (2, 3, 4))


def test_resident_gpu_locks_and_pressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for gpu in "123":
        (tmp_path / f"cog4d-multi-object-gpu{gpu}.lock").touch()
    original = Path.open

    def open_file(path: Path, mode: str) -> IO[Any]:
        return original(tmp_path / path.name, mode)

    monkeypatch.setattr(Path, "open", open_file)
    monkeypatch.setattr(Path, "read_text", lambda _: "MemAvailable: 70000000 kB")
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, text: "301,0" if args[2] == "1" else "12,0",
    )
    with ExitStack() as first, ExitStack() as second:
        assert g49_match._devices("0", "0,1,2,3", first) == ["0", "2", "3"]
        assert g49_match._devices("4", "4,2,3", second) == ["4"]
    with ExitStack() as later:
        assert g49_match._devices("4", "4,2,3", later) == ["4", "2", "3"]
        monkeypatch.setattr(Path, "read_text", lambda _: "MemAvailable: 8192 kB")
        assert g49_match._devices("0", "0,5", later) == ["0"]


@pytest.mark.parametrize(
    "stage,count",
    [
        ("proposals", 15),
        ("anchors", 8),
        ("raw-match", 5),
        ("anchor-match", 16),
        ("match", 16),
    ],
)
def test_slots_and_fits(stage: str, count: int) -> None:
    slots = scheduler._shards(stage)
    assert len(slots) == len(set(slots)) == count
    for slot in slots:
        jobs = scheduler._commands(stage, Path("r2"), slot, "7")
        if stage in scheduler.FITS:
            assert jobs[0][-5:] == [stage, "--slot", slot, "--gpu", "7"]
            assert jobs[1][-3:] == [scheduler.FITS[stage], "--slot", slot]
        else:
            assert jobs[0][-2:] == ["7", slot]
            if stage == "proposals":
                assert jobs[0][-3] == ("g14" if slot.isdecimal() else "g06")


def test_match_queue_uses_support_and_preserves_slot_ids(tmp_path: Path) -> None:
    manifest = tmp_path / "goal19_20261215/rebuild/verified.json"
    manifest.parent.mkdir(parents=True)
    rows = [{"index": i, "support": [0] * (i % 3 + 1)} for i in reversed(range(16))]
    manifest.write_text(json.dumps({"rows": rows}))
    # Ties follow the original shard order, independent of manifest order.
    assert list(scheduler._queue(tmp_path, "raw-match")) == ["2", "1", "13", "9", "15"]
    for stage in ("anchor-match", "match"):
        assert list(scheduler._queue(tmp_path, stage)) == [
            str(i) for i in sorted(range(16), key=lambda i: -(i % 3))
        ]
    for stage in ("proposals", "anchors"):
        assert tuple(scheduler._queue(tmp_path, stage)) == scheduler._shards(stage)


@pytest.mark.parametrize("stage", scheduler.FITS)
def test_match_queue_falls_back_on_missing_support(tmp_path: Path, stage: str) -> None:
    slots = scheduler._shards(stage)
    assert tuple(scheduler._queue(tmp_path, stage)) == slots
    manifest = tmp_path / "goal19_20261215/rebuild/verified.json"
    manifest.parent.mkdir(parents=True)
    rows = [{"index": int(slot), "support": [0] * i} for i, slot in enumerate(slots)]
    manifest.write_text(json.dumps({"rows": rows[:-1]}))
    assert tuple(scheduler._queue(tmp_path, stage)) == slots


def test_proposals_use_peak_ram_and_skip_busy_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = threading.Barrier(5, timeout=5)
    calls: list[list[str]] = []
    lock = threading.Lock()

    def record(cmd: list[str], *, check: bool) -> None:
        with lock:
            calls.append(cmd)
            first = len(calls) <= 5
        if first:
            barrier.wait()

    monkeypatch.setattr(scheduler, "_available", lambda: 123 * scheduler.GIB)
    monkeypatch.setattr(scheduler, "_ready", lambda gpu: gpu != "0")
    monkeypatch.setattr(subprocess, "run", record)
    scheduler.dispatch(Path("r1"), "0,1,2,3,4,5,6,7", "proposals")
    assert len(calls) == 15 and {c[-2] for c in calls[:5]} == set("12345")
    assert "0" not in {c[-2] for c in calls}
    assert {c[-1] for c in calls} == set(scheduler._shards("proposals"))
