"""Exercise the compact launcher with the real worker archive and synthetic files."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cog4d.cli import _parser
from cog4d.runtime import g49
from cog4d.runtime import g49_bundle as bundle
from cog4d.runtime import g49_outputs as outputs
from cog4d.runtime.g49_parallel import SCENES, release_pairs
from cog4d.runtime.g49_scenes import _profile


def _save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))
    return bundle.digest(path)


def _synthetic(code, trial):
    all_scenes = json.loads((code / "round3/seven.json").read_bytes())["scenes"]
    depth = trial / "goal18_20261215/depth"
    clouds = {}
    for scene, entry in all_scenes.items():
        entry["run"] = f"{scene}_{_profile(scene)[0]}"
        base = trial / "round3/runs" / entry["run"] / "run"
        bg = "background/unowned_observed_environment.ply"
        background = {"path": bg, "sha256": _save(base / bg, scene)}
        split = _save(
            base / "scene_decomposition.json",
            {"unowned_observed_environment": background},
        )
        foundation = _save(
            base / "run_manifest.json", {"decomposition_manifest": {"sha256": split}}
        )
        entry["manifest_hash"] = _save(
            base / "full_run_manifest.json", {"foundation_sha": foundation}
        )
        sequence = [
            {
                "frame_index": i,
                "frame_id": f"{i:05d}",
                "camera_id": "cam1",
                "timestamp": i / 30,
            }
            for i in range(entry["frames"])
        ]
        geometry = [
            dict(
                row,
                t_world_from_camera=[[1]],
                coordinate={"space": "world"},
                source_resolution=[10, 10],
                processed_resolution=[8, 8],
                world_raw={"path": "do-not-export.npy"},
            )
            for row in sequence
        ]
        entry["sequence_sha"] = _save(
            base / "inputs/sequence_manifest.json", {"frames": sequence}
        )
        entry["geometry_manifest"] = _save(
            base / "geometry_manifest.json", {"frames": geometry}
        )
        clouds[scene] = {"hash": _save(depth / f"{scene}.npz", {"static": scene})}
    _save(depth / "lock.json", {"scenes": clouds})
    _save(trial / "round3/seven.json", {"scenes": all_scenes})
    rows = []
    for i in range(16):
        scene = SCENES[i % 7]
        name = f"goal41_20261216/assets/{i}.ply"
        rows.append(
            {
                "s": scene,
                "u": f"track{i}",
                "path": name,
                "mesh": _save(trial / name, i),
                "poses": dict.fromkeys(range(90 if i % 7 == 0 else 129 - (i == 1) * 3)),
            }
        )
    checksum = _save(
        trial / "fixed_R.json", {"stage": "G43+guided_to_fixed_R", "rows": rows}
    )
    (trial / "predictions.done").write_text(
        f"{checksum}  /opt/cog4d/{bundle.DRIVER}/{trial.name}/fixed_R.json\n"
    )
    _save(trial / "steps/bridge.log", "history")
    _save(trial / "junk/cache.npy", "temporary")
    for name in (".g50-npy", ".g50-large"):
        _save(trial.parent / name / "key", "temporary")
    return checksum


@pytest.fixture
def tree(tmp_path):
    code = tmp_path / "out/.work/multi_object"
    source = code / bundle.DRIVER / "r1"
    dest = tmp_path / "out/multi_object" / bundle.DRIVER / "r1"
    info = {
        s: {"frames": 1, "input_rgb_hashes": ["rgb"], "query_sha": "prompt"}
        for s in SCENES
    }
    _save(code / "round3/seven.json", {"scenes": info})
    _synthetic(code, source)
    return code, source, dest


@pytest.mark.parametrize("bad", ["background", "camera", "symlink", "depth", "receipt"])
def test_failed_publication_keeps_recoverable_trial(tree, bad):
    code, source, dest = tree
    base = source / "round3/runs/ball_recover/run"
    if bad == "symlink":
        (base / "background").rename(base / "external")
        (base / "background").symlink_to(base / "external")
    else:
        damaged = {
            "depth": source / "goal18_20261215/depth/ball.npz",
            "background": base / "background/unowned_observed_environment.ply",
            "camera": base / "geometry_manifest.json",
            "receipt": source / "predictions.done",
        }
        damaged[bad].write_text("corrupt")
    with pytest.raises(ValueError):
        outputs.publish(code, source, dest)
    assert not dest.exists()
    assert not list(source.parent.glob(".publish-*"))
    assert (source / "junk/cache.npy").is_file()


def test_release_only_consumed_pairs(tree, monkeypatch):
    code, source, _ = tree
    (code / ".compact").touch()
    for name in ("matches7", "matches8", "retry", "poses"):
        _save(source / f"steps/{name}.ok", "ok")
    pairs = source / "round3/runs/ball_recover/run/correspondences"
    alias = source / "round5/shape/bottle/full/run/correspondences"
    later = source / "goal41_20261216/match/observation_source_pixels.npy"
    for path in (pairs / "match", alias / "match", later):
        _save(path, "pixels")
    monkeypatch.setenv("COG4D_KEEP_INTERMEDIATES", "0")
    with pytest.raises(ValueError, match="scale"):
        release_pairs(source)
    _save(source / "steps/scale.ok", "ok")
    monkeypatch.setenv("COG4D_KEEP_INTERMEDIATES", "1")
    release_pairs(source)
    assert pairs.is_dir() and alias.is_dir()
    monkeypatch.setenv("COG4D_KEEP_INTERMEDIATES", "0")
    release_pairs(source)
    assert not pairs.exists() and not alias.exists() and later.is_file()
    with pytest.raises(ValueError, match="workspace|manifest"):
        outputs.release_trial(code.parent.parent, "r1")
    assert source.exists()


@pytest.mark.skipif(shutil.which("g++") is None, reason="The renderer requires g++")
def test_frozen_scorer_accepts_compact_prediction_inputs(tmp_path):
    code = bundle.extract(tmp_path / "out/.work")
    scratch = code / bundle.DRIVER / "r1"
    target = tmp_path / "out/multi_object" / bundle.DRIVER / "r1"
    _synthetic(code, scratch)
    outputs.publish(code, scratch, target)
    shutil.rmtree(scratch)
    subprocess.run([sys.executable, "-B", "build_renderer.py"], cwd=code, check=True)
    # The reference is intentionally absent. This boundary follows validation
    # of all mesh, pose and static inputs by the original evaluation script.
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            str(code.parent / "benchmark/evaluate.py"),
            str(target),
            "--check-only",
            "--resources",
            str(tmp_path / "no-reference"),
            "--sensor",
            str(tmp_path / "no-sensor"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert process.returncode == 2
    assert (
        "Missing or empty: resources/" in process.stderr
        and "gt_manifest.json" in process.stderr
    )


def test_resume_scoring_after_compaction(tmp_path, monkeypatch):
    root = tmp_path / "out"
    env = tmp_path / "python"
    (env / "bin").mkdir(parents=True)
    (env / "bin/python").symlink_to(sys.executable)
    args = _parser().parse_args(
        [
            "reconstruct",
            str(tmp_path),
            str(root),
            "--profile",
            "g49-a",
            "--trials",
            "2",
            "--gpus",
            "0,1",
            "--mast3r-batch-size",
            "1",
            "--backends",
            str(tmp_path),
            "--weights",
            str(tmp_path),
            "--main-env",
            str(env),
            "--sam3d-env",
            str(env),
            "--resources",
            str(tmp_path),
        ]
    )
    work = root / ".work"
    code = work / "multi_object"
    jobs = {}
    evaluations = []

    def worker(cmd, **kwargs):
        assert kwargs["check"]
        if "build_renderer.py" in cmd:
            target = code / "goal46_20261216/shape/draw.so"
            target.write_bytes(b"test")
            target.with_suffix(".sha256").write_text(bundle.digest(target))
        elif "parallel_predict.sh" in cmd:
            assert cmd[-1] not in jobs
            jobs[cmd[-1]] = _synthetic(code, code / bundle.DRIVER / cmd[-1])
        elif cmd[2].endswith("/benchmark/evaluate.py"):
            trial = Path(cmd[3])
            assert trial.parent == root / "multi_object" / bundle.DRIVER
            assert (work / "benchmark/evaluate.py").is_file()
            assert bundle.digest(trial / "fixed_R.json") == jobs[trial.name]
            for name in (trial.name, ".g50-npy", ".g50-large"):
                assert not (code / bundle.DRIVER / name).exists()
            evaluations.append(trial.name)
            if len(evaluations) == 1:
                _save(trial / "evaluation/partial", "retry")
                raise RuntimeError("interrupted scoring")
            assert not (trial / "evaluation/partial").exists()
            _save(trial / "evaluation/scores.json", {})

    def summary(scores, target, *, bundle_root):
        assert bundle_root == work
        assert all(s.is_file() for s in scores)
        _save(target, {"count": len(scores)})
        return {"mean": {}}

    monkeypatch.setattr(g49.shutil, "which", lambda _: "bwrap")
    monkeypatch.setattr(g49, "_sandbox", lambda *_: ["sandbox"])
    monkeypatch.setattr(g49, "_weights", lambda *_: {})
    monkeypatch.setattr(bundle, "stage_backends", lambda *_: "native")
    monkeypatch.setattr(
        bundle, "git", lambda _, op, *a: "native" if op == "rev-parse" else ""
    )
    monkeypatch.setattr(subprocess, "run", worker)
    monkeypatch.setattr(g49, "summarize", summary)
    with pytest.raises(RuntimeError, match="interrupted scoring"):
        g49.run(args)
    assert work.is_dir() and not (root / "completed.json").exists()
    (root / "user-note").touch()
    args.resume = True
    args.keep_intermediates = True
    with pytest.raises(ValueError, match="keep-intermediates"):
        g49.run(args)
    args.keep_intermediates = False
    assert g49.run(args) == 0
    assert list(jobs) == ["r1", "r2"] and evaluations == ["r1", "r1", "r2"]
    assert not work.exists() and (root / "user-note").exists()
    assert (root / "completed.json").exists()
    assert json.loads((root / "summary.json").read_bytes()) == {"count": 2}
    for name in jobs:
        trial = root / "multi_object" / bundle.DRIVER / name
        outputs.verify(trial)
        assert not (trial / "junk").exists()
        assert (trial / "steps/bridge.log").is_file()
        items = list(trial.glob("sequences/*/camera.json"))
        assert sum(len(json.loads(p.read_bytes())["frames"]) for p in items) == 991
        assert "world_raw" not in items[0].read_text()
        objects = list(trial.glob("sequences/*/objects/*.ply"))
        assert len(objects) == 16 and all(p.stat().st_nlink == 2 for p in objects)
    with pytest.raises(ValueError, match="already completed"):
        g49.run(args)
