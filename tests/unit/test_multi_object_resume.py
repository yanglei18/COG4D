"""Interruptions must never turn partial work into a completed prediction."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from cog4d.cli import _parser
from cog4d.runtime import g49, g49_schedule
from cog4d.runtime import g49_bundle as bundle
from cog4d.runtime import g49_resume as resume
from cog4d.runtime.g49_parallel import SCENES


def _finish(trial):
    trial.mkdir(parents=True)
    mesh = trial / "mesh.ply"
    mesh.write_bytes(b"mesh")
    depth = trial / "goal18_20261215/depth"
    depth.mkdir(parents=True)
    records = {}
    for scene in SCENES:
        cloud = depth / f"{scene}.npz"
        cloud.write_bytes(b"cloud")
        records[scene] = {"hash": bundle.digest(cloud)}
    (depth / "lock.json").write_text(json.dumps({"scenes": records}))
    rows = [
        {
            "s": SCENES[i % 7],
            "u": str(i),
            "path": mesh.name,
            "mesh": bundle.digest(mesh),
            "poses": dict.fromkeys(range(121 + (i < 8))),
        }
        for i in range(16)
    ]
    fixed = trial / "fixed_R.json"
    fixed.write_text(json.dumps({"stage": "G43+guided_to_fixed_R", "rows": rows}))
    (trial / "predictions.done").write_text(
        f"{bundle.digest(fixed)}  /opt/cog4d/{bundle.DRIVER}/{trial.name}/fixed_R.json\n"
    )


def test_completed_prediction_and_interrupted_scoring(tmp_path: Path) -> None:
    code = tmp_path.resolve() / "multi_object"
    trial = code / bundle.DRIVER / "r1"
    _finish(trial)
    assert resume.prediction_command(code, trial) is None
    output = trial / "evaluation"
    output.mkdir()
    (output / "partial").touch()
    assert resume.needs_evaluation(code.parent, trial)
    assert not output.exists()
    assert (
        len(list((code.parent / ".interrupted").glob("r1-evaluation-*/partial"))) == 1
    )
    output.mkdir()
    (output / "scores.json").touch()
    assert not resume.needs_evaluation(code.parent, trial)
    static = trial / "goal18_20261215/depth/pan.npz"
    static.write_bytes(b"changed")
    with pytest.raises(ValueError, match="static geometry"):
        resume.prediction_command(code, trial)
    static.write_bytes(b"cloud")
    (trial / "mesh.ply").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mesh"):
        resume.prediction_command(code, trial)
    (trial / "fixed_R.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        resume.prediction_command(code, trial)
    (trial / "predictions.done").unlink()
    with pytest.raises(ValueError, match="receipt"):
        resume.prediction_command(code, trial)
    assert (output / "scores.json").is_file()


def test_incomplete_slots_only(tmp_path: Path) -> None:
    code = bundle.extract(tmp_path.resolve() / "run")
    g49_schedule.install(code, "3,2,1,0", 1)
    trial = code / bundle.DRIVER / "r1"
    (trial / "steps").mkdir(parents=True)
    (trial / "steps/bridge.ok").write_text("completed")
    saved = trial / "goal41_20261216/match"
    saved.mkdir(parents=True)
    (saved / "m1a.status").write_text("0")
    (saved / "m1a").mkdir()
    (saved.parent / "fit").mkdir()
    (saved.parent / "fit/points_fresh1.npz").touch()
    (saved / "m3a.status").write_text("0")
    (saved.parent / "direct").mkdir()
    (saved.parent / "direct/pred_fresh3.json").touch()
    (saved / "m2a").mkdir()
    fail = trial / "goal42_20261216/match"
    fail.mkdir(parents=True)
    (fail / "m10a.status").write_text("42")
    (fail / "m10a-cache").mkdir()
    command = resume.prediction_command(code, trial)
    assert (saved / "m1a.status").read_text() == "0"
    assert (saved / "m1a").is_dir()
    assert not (saved / "m2a").exists()
    assert not (fail / "m10a.status").exists()
    (backup,) = (code.parent / ".interrupted").glob("r1-matches-*")
    assert (backup / "m2a").is_dir()
    assert (backup / "points_fresh1.npz").is_file()
    assert (backup / "pred_fresh3.json").is_file()
    assert (backup / "m10a-cache").is_dir()
    assert (backup / "m10a.status").read_text() == "42"
    script = command[2]
    assert "step swap" not in script and "step setup" not in script
    assert "stamp init" not in script and "stamp bridge" not in script
    assert "step check\npair match direct\nstep path\nstep finish" in script
    assert "sha256sum -c" in script
    subprocess.run(["bash", "-n", "-c", script], check=True)
    # Check both nested Bash programs, without running a GPU job.
    for marker in ("bash -c ", "stamp solve bash -c "):
        body = script[script.index(marker) + len(marker) :]
        script = next(iter(shlex.shlex(body, posix=True)))
        subprocess.run(["bash", "-n", "-c", script], check=True)
    assert 'g49_parallel.py --gpus 3,2,1,0 --trial "$trial" --stage "$1"' in script


def test_lock_and_wrong_output(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    with (
        resume.exclusive(root),
        pytest.raises(RuntimeError, match="already active"),
        resume.exclusive(root),
    ):
        pytest.fail("simultaneous recovery")
    with resume.exclusive(root):
        pass
    code = root / "multi_object"
    driver = code / bundle.DRIVER
    driver.mkdir(parents=True)
    other = root / "other"
    other.mkdir()
    (driver / "r1").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        resume.prediction_command(code, driver / "r1")
    assert not list(other.iterdir())


def test_resume_rechecks_configuration_and_runs_only_missing_work(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve() / "output"
    env = tmp_path / "python"
    (env / "bin").mkdir(parents=True)
    (env / "bin/python").symlink_to(sys.executable)
    command = [
        "reconstruct",
        str(tmp_path),
        str(root),
        "--profile",
        "g49-a",
        "--keep-intermediates",
        "--gpus",
        "0,1",
        "--trials",
        "2",
        "--weights",
        str(tmp_path),
        "--backends",
        str(tmp_path),
        "--main-env",
        str(env),
        "--sam3d-env",
        str(env),
        "--resources",
        str(tmp_path),
    ]
    parser = _parser()
    operations = []
    summaries = []

    def worker(cmd, **kwargs):
        assert kwargs["check"]
        operations.append(cmd)
        if "build_renderer.py" in cmd:
            path = root / "multi_object/goal46_20261216/shape/draw.so"
            path.write_bytes(b"test")
            path.with_suffix(".sha256").write_text(bundle.digest(path))
        if cmd[-1] == "r1":
            raise RuntimeError("simulated interruption")

    def summarize(scores, _, *, bundle_root):
        assert bundle_root == root
        summaries.append(len(scores))
        return {"mean": {}}

    monkeypatch.setattr(g49.shutil, "which", lambda _: "bwrap")
    monkeypatch.setattr(bundle, "stage_backends", lambda *_: "native")
    monkeypatch.setattr(
        bundle,
        "git",
        lambda path, command, *_: "native" if command == "rev-parse" else "",
    )
    monkeypatch.setattr(g49, "_weights", lambda *_: {"a": "pinned"})
    monkeypatch.setattr(g49, "_sandbox", lambda *_: ["sandbox"])
    monkeypatch.setattr(subprocess, "run", worker)
    monkeypatch.setattr(g49, "summarize", summarize)
    with pytest.raises(RuntimeError, match="simulated"):
        g49.run(parser.parse_args(command))
    trial = root / "multi_object" / bundle.DRIVER / "r1"
    _finish(trial)
    (trial / "evaluation").mkdir()
    (trial / "evaluation/scores.json").touch()
    saved = (root / "manifest.json").read_bytes()
    operations.clear()
    args = parser.parse_args(command + ["--resume"])
    with pytest.raises(ValueError, match="check|prediction"):
        g49.run(parser.parse_args(command + ["--resume", "--check-only"]))
    args.trials = 1
    with pytest.raises(ValueError, match="trials"):
        g49.run(args)
    assert not operations
    args.trials = 2
    assert g49.run(args) == 0
    assert len(operations) == 3
    assert "check.py" in operations[0]
    assert operations[1][-3:] == ["bash", "parallel_predict.sh", "r2"]
    assert str(trial.parent / "r2") in operations[2]
    assert summaries == [1, 2]
    assert (root / "manifest.json").read_bytes() == saved
    (root / "multi_object/parallel_predict.sh").write_text("exit 0")
    with pytest.raises(ValueError, match="source changed"):
        g49.run(args)
    assert len(operations) == 3
