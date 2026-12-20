"""Contract tests for the Multi-Object reconstruction pipeline."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cog4d.cli import _parser
from cog4d.runtime import g49, g49_bundle


def test_profile_uses_its_own_prompts_and_full_sequence() -> None:
    parser = _parser()
    command = ["reconstruct", "rgb", "out", "--profile", "g49-a"]
    with pytest.raises(SystemExit):
        parser.parse_args([*command, "--text", "cup"])
    with pytest.raises(SystemExit):
        parser.parse_args(["reconstruct", "rgb", "out"])
    args = parser.parse_args(
        [
            *command,
            "--backends",
            "models",
            "--weights",
            "weights",
            "--main-env",
            "main",
            "--sam3d-env",
            "sam3d",
            "--num-frames",
            "1",
        ]
    )
    with pytest.raises(ValueError, match="num-frames"):
        args.handler(args)
    generic = parser.parse_args(
        ["reconstruct", "rgb", "out", "--text", "cup", "--trials", "2"]
    )
    with pytest.raises(ValueError, match="profile"):
        generic.handler(generic)
    resident = parser.parse_args([*command, "--mast3r-batch-size", "1"])
    with pytest.raises(ValueError, match="requires --gpus"):
        resident.handler(resident)
    with pytest.raises(SystemExit):
        parser.parse_args([*command, "--mast3r-batch-size", "33"])


def test_frozen_inventory_and_private_bridge(tmp_path: Path) -> None:
    root = tmp_path / "new"
    code = g49_bundle.extract(root)
    with pytest.raises(FileExistsError):
        g49_bundle.extract(root)
    subprocess.run([sys.executable, "-B", "check.py"], cwd=code, check=True)
    scenes = json.loads((code / "round3/seven.json").read_bytes())["scenes"]
    assert len(scenes) == 7
    assert sum(len(row["input_rgb_hashes"]) for row in scenes.values()) == 991
    g49_bundle.bridge(root / "native")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """
import sys
sys.path.insert(0, "native")
from sam4d_pipeline.pi3x.runner import run_pi3x_long_sequence
from sam4d_pipeline.geometry.processing import to_pytorch3d_coords, resize_pointmap
from sam4d_pipeline.sam3.tracker import run_sam3_tracking_native
from sam4d_pipeline.alignment.mast3r.matcher import _run_mast3r_matches
from sam4d_pipeline.mesh.colors import select_sam3d_vertices_faces_colors
for func in (run_pi3x_long_sequence, to_pytorch3d_coords, resize_pointmap,
             run_sam3_tracking_native, _run_mast3r_matches,
             select_sam3d_vertices_faces_colors):
    assert func.__module__.startswith("cog4d_native.")
""",
        ],
        cwd=root,
        check=True,
    )


def test_weights_verify_full_inventory_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = g49_bundle.extract(tmp_path / "new")
    manifest = Path(__file__).resolve().parents[2] / "configs/multi-object/weights.json"
    pins = json.loads(manifest.read_text())
    assert len(pins) == 19
    for name in pins:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"sample")
    seen = []

    def digest(path: Path) -> str:
        name = path.relative_to(tmp_path).as_posix()
        seen.append(name)
        return pins[name]

    monkeypatch.setattr(g49_bundle, "digest", digest)
    assert g49._weights(code, tmp_path, manifest) == pins
    assert sorted(seen) == sorted(pins)
    assert g49._weights(code, tmp_path) == pins
    bad = tmp_path / "bad.json"
    for keys in ({}, {**pins, "extra": "sha"}):
        bad.write_text(json.dumps(keys))
        with pytest.raises(ValueError, match="file list"):
            g49._weights(code, tmp_path, bad)
    pins["sam3/sam3.pt"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch: sam3/sam3.pt"):
        g49._weights(code, tmp_path, manifest)
    (tmp_path / "sam3/sam3.pt").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="empty model"):
        g49._weights(code, tmp_path, manifest)


def test_corrupt_bundle_stops_before_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(g49_bundle, "DIGEST", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        g49_bundle.extract(tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_profile_starts_each_trial_from_rgb_without_reference_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "out"
    sources = tmp_path / "models"
    for name in ("mast3r", "sam3d", "dinov2"):
        (sources / name).mkdir(parents=True)
    for model in g49._MODELS:
        (sources / model).parent.mkdir(parents=True, exist_ok=True)
        (sources / model).write_bytes(b"sample")
    code = root / "multi_object"
    code.mkdir(parents=True)
    (root / "native").mkdir()
    env = tmp_path / "python"
    (env / "bin").mkdir(parents=True)
    (env / "bin/python").symlink_to(sys.executable)
    gt = tmp_path / "private_reference"
    gt.mkdir()
    command = [
        "reconstruct",
        str(tmp_path),
        str(root),
        "--profile",
        "g49-a",
        "--keep-intermediates",
        "--backends",
        str(sources),
        "--weights",
        str(sources),
        "--main-env",
        str(env),
        "--sam3d-env",
        str(env),
        "--trials",
        "3",
        "--resources",
        str(gt),
    ]
    args: argparse.Namespace = _parser().parse_args(command)
    operations: list[list[str]] = []

    def record(cmd: list[str], **kwargs: Any) -> None:
        assert kwargs["check"]
        operations.append(cmd)

    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/bwrap")
    monkeypatch.setattr(g49_bundle, "extract", lambda _: code)
    monkeypatch.setattr(g49_bundle, "stage_backends", lambda *_: "native")
    monkeypatch.setattr(g49_bundle, "digest", lambda _: "sha")
    monkeypatch.setattr(g49, "_weights", lambda *_: {})
    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.setattr(g49, "summarize", lambda scores, _, **kw: {"mean": len(scores)})
    assert args.handler(args) == 0
    assert len(operations) == 8
    assert [cmd[-1] for cmd in operations[2::2]] == ["r1", "r2", "r3"]
    for index, cmd in enumerate(operations[2::2]):
        assert cmd[-2] == "predict.sh"
        assert os.fspath(gt) not in cmd
        assert os.fspath(root / "native") in cmd
        score = operations[3 + index * 2]
        assert os.fspath(gt) in score and score[3].endswith("/" + cmd[-1])
    operations.clear()
    args.check_only = True
    assert args.handler(args) == 0
    assert len(operations) == 2 and operations[-1][-2] == "--inputs"
    operations.clear()
    args.check_only = False
    args.first_trial = 2
    args.gpus = "2,3,4,5"
    with pytest.raises(ValueError, match="repeat labels"):
        args.handler(args)
    args.trials = 2
    monkeypatch.setattr("cog4d.runtime.g49_schedule.install", lambda *_: {"x": "a"})
    assert args.handler(args) == 0
    assert [cmd[-2:] for cmd in operations[2::2]] == [
        ["parallel_predict.sh", "r2"],
        ["parallel_predict.sh", "r3"],
    ]
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["gpus"] == ["2", "3", "4", "5"]
    assert manifest["scheduler"] == {"x": "a"}
