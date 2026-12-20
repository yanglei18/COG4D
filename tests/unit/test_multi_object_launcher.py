"""Check both public launchers without downloading models or starting GPU jobs."""

import os
from pathlib import Path
import subprocess

import pytest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
LAUNCHERS = ("run_multi_object.sh", "run_g49_a.sh")


@pytest.mark.parametrize("mode", ["check", "predict", "evaluate"])
def test_multi_object_launcher(tmp_path: Path, mode: str) -> None:
    env = os.environ.copy()
    for key in ("SENSOR", "BACKENDS", "WEIGHTS", "MAIN", "SAM3D", "REFERENCE_A"):
        env[key] = str(tmp_path / f"test {key}")
    output = str(tmp_path / "new output")
    # Trace arguments at both process boundaries, including paths with spaces.
    for name in ("python", "cog4d"):
        stub = tmp_path / name
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "${0##*/}" "$@"\n')
        stub.chmod(0o755)
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    expected = []
    if mode == "evaluate":
        expected += [
            "python", str(SCRIPTS / "check_reference.py"),
            "--resources", env["REFERENCE_A"], "--sensor", env["SENSOR"],
        ]
    expected += [
        "python", str(SCRIPTS / "setup_backends.py"),
        "--backends", env["BACKENDS"], "--weights", env["WEIGHTS"], "--check-only",
        "python", str(SCRIPTS / "download_models.py"),
        "--weights", env["WEIGHTS"], "--check-only",
        "cog4d", "reconstruct", env["SENSOR"], output, "--profile", "g49-a",
        "--backends", env["BACKENDS"], "--weights", env["WEIGHTS"],
        "--main-env", env["MAIN"], "--sam3d-env", env["SAM3D"],
        "--gpus", "0,1,2,3,4,5,6,7", "--mast3r-batch-size", "1",
    ]
    if mode == "check":
        expected.append("--check-only")
    elif mode == "evaluate":
        expected += ["--resources", env["REFERENCE_A"]]
    for name in LAUNCHERS:
        result = subprocess.run(
            ["bash", str(SCRIPTS / name), mode, output],
            cwd=tmp_path, env=env, check=True, text=True, capture_output=True,
        )
        assert result.stdout.splitlines() == expected
