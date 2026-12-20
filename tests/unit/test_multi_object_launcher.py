"""Check both public launchers without downloading models or starting GPU jobs."""

import os
from pathlib import Path
import subprocess

import pytest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
LAUNCHERS = ("run_multi_object.sh", "run_g49_a.sh")


@pytest.mark.parametrize(
    ("mode", "data_vars"),
    [
        ("check", ()),
        ("predict", ()),
        ("evaluate", ("EVAL_DATA",)),
        ("evaluate", ("REFERENCE_A",)),
        ("evaluate", ("EVAL_DATA", "REFERENCE_A")),
    ],
)
@pytest.mark.parametrize("custom", [False, True])
def test_multi_object_launcher(
    tmp_path: Path, mode: str, data_vars: tuple[str, ...], custom: bool
) -> None:
    env = os.environ.copy()
    for key in ("EVAL_DATA", "REFERENCE_A"):
        env.pop(key, None)
    for key in ("SENSOR", "BACKENDS", "WEIGHTS", "MAIN", "SAM3D", *data_vars):
        env[key] = str(tmp_path / f"test {key}")
    output = str(tmp_path / "new output")
    devices = "2,3" if custom else "0,1,2,3,4,5,6,7"
    batch = "2" if custom else "1"
    repeats = ["--first-trial", "2", "--trials", "2"] if custom else []
    options = [*repeats, "--mast3r-batch-size", batch, "--gpus", devices] if custom else []
    # Trace arguments at both process boundaries, including paths with spaces.
    for name in ("python", "cog4d"):
        stub = tmp_path / name
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "${0##*/}" "$@"\n')
        stub.chmod(0o755)
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    expected = []
    if mode == "evaluate":
        data = env[data_vars[0]]
        Path(data).mkdir()
        manifest = "reference-a.json" if data_vars[0] == "REFERENCE_A" else "multi-object-evaluation.json"
        (Path(data) / manifest).touch()
        expected += [
            "python", str(SCRIPTS / "download_reference.py"),
            "--resources", data, "--check-only",
            "python", str(SCRIPTS / "check_reference.py"),
            "--resources", data, "--sensor", env["SENSOR"],
        ]
    expected += [
        "python", str(SCRIPTS / "setup_backends.py"),
        "--backends", env["BACKENDS"], "--weights", env["WEIGHTS"], "--check-only",
        "python", str(SCRIPTS / "download_models.py"),
        "--weights", env["WEIGHTS"], "--check-only",
        "cog4d", "reconstruct", env["SENSOR"], output, "--profile", "g49-a",
        "--backends", env["BACKENDS"], "--weights", env["WEIGHTS"],
        "--main-env", env["MAIN"], "--sam3d-env", env["SAM3D"],
        "--gpus", devices, "--mast3r-batch-size", batch, *repeats,
    ]
    if mode == "check":
        expected.append("--check-only")
    elif mode == "evaluate":
        expected += ["--resources", data]
    for name in LAUNCHERS:
        result = subprocess.run(
            ["bash", str(SCRIPTS / name), mode, output, *options],
            cwd=tmp_path, env=env, check=True, text=True, capture_output=True,
        )
        assert result.stdout.splitlines() == expected


@pytest.mark.parametrize("options", [["--gpus"], ["--profile", "unknown"]])
def test_launcher_rejects_missing_or_unknown_options(tmp_path: Path, options: list[str]) -> None:
    result = subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "predict", str(tmp_path / "out"), *options],
        text=True, capture_output=True,
    )
    assert result.returncode == 2
    assert "Usage:" in result.stderr


def test_missing_evaluation_data_points_to_public_variable(tmp_path: Path) -> None:
    env = os.environ.copy()
    for key in ("EVAL_DATA", "REFERENCE_A"):
        env.pop(key, None)
    result = subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "evaluate", str(tmp_path / "output")],
        env=env, text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Set EVAL_DATA" in result.stderr
    assert "REFERENCE_A" not in result.stderr
