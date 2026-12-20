"""Check both public launchers without downloading models or starting GPU jobs."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
LAUNCHERS = ("run_multi_object.sh", "run_g49_a.sh")


@pytest.mark.parametrize("prefix", [None, "base", "cog4d"])
def test_installer_requires_cog4d_conda_env(tmp_path: Path, prefix: str | None) -> None:
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    if prefix:
        env["CONDA_PREFIX"] = str(tmp_path / prefix)
        if prefix == "base":
            (tmp_path / prefix / "conda-meta").mkdir(parents=True)
        else:
            # An unrelated directory named cog4d is not a Conda environment.
            (tmp_path / prefix).mkdir()
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install.sh")], cwd=tmp_path, env=env,
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 1
    assert "conda activate cog4d" in result.stderr
    assert not list(tmp_path.rglob(".cog4d"))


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
        "cog4d", "reconstruct", env["SENSOR"], output, "--profile", "g49-a",
        "--backends", env["BACKENDS"], "--weights", env["WEIGHTS"],
        "--weights-manifest", str(SCRIPTS / "../configs/multi-object/weights.json"),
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


@pytest.mark.parametrize("mode", ["predict", "evaluate"])
def test_resume_is_explicit(tmp_path: Path, installed: dict[str, str], mode: str) -> None:
    output = tmp_path / "interrupted run"
    output.mkdir()
    (tmp_path / "cog4d-run/multi-object-eval").mkdir(parents=True)
    cmd = ["bash", str(SCRIPTS / LAUNCHERS[0]), mode, str(output)]

    def launch(*flags):
        return subprocess.run([*cmd, *flags], env=installed, text=True, capture_output=True, check=False)

    assert "manifest.json" in launch("--resume").stderr
    (output / "manifest.json").write_text("{}")
    assert "new output directory" in launch().stderr
    result = launch("--resume", "--gpus", "2,3")
    assert result.returncode == 0
    assert result.stdout.splitlines().count("--resume") == 1
    cmd[2] = "check"
    assert launch("--resume").returncode == 2
    cmd[2] = "score"
    assert launch("--resume").returncode == 2


@pytest.mark.parametrize("options", [["--gpus"], ["--profile", "unknown"]])
def test_launcher_rejects_missing_or_unknown_options(tmp_path: Path, options: list[str]) -> None:
    result = subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "predict", str(tmp_path / "out"), *options],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 2
    assert "Usage:" in result.stderr


def test_missing_evaluation_data_points_to_public_variable(tmp_path: Path) -> None:
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "SENSOR": "rgb", "MAIN": "a", "SAM3D": "b"}
    result = subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "evaluate", str(tmp_path / "output")],
        env=env, text=True, capture_output=True, check=False,
    )
    assert result.returncode != 0
    assert "Set EVAL_DATA" in result.stderr
    assert "REFERENCE_A" not in result.stderr


@pytest.fixture
def installed(tmp_path: Path) -> dict[str, str]:
    prefix = tmp_path / "conda env"
    runtime = prefix / ".cog4d"
    for tool in ("bin/python", "bin/cog4d", ".cog4d/main/bin/python", ".cog4d/sam3d/bin/python"):
        stub = prefix / tool
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n')
        stub.chmod(0o755)
    (runtime / "ready").touch()
    for name in ("python", "cog4d"):
        shadow = tmp_path / name
        shadow.write_text("#!/bin/sh\nexit 99\n")
        shadow.chmod(0o755)
    return {"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path),
                "SENSOR": "test RGB", "CONDA_PREFIX": str(prefix)}


@pytest.mark.parametrize("mode", ["check", "predict", "evaluate"])
@pytest.mark.parametrize("custom", [False, True])
def test_installed_defaults(tmp_path: Path, installed: dict[str, str], mode: str, custom: bool) -> None:
    prefix = Path(installed["CONDA_PREFIX"])
    runtime = prefix / ".cog4d"
    work = tmp_path / "cog4d-run"
    if custom:
        work = tmp_path / "custom work"
        installed.update(WORK=str(work), MAIN=str(prefix), WEIGHTS="custom weights")
    data = work / "multi-object-eval"
    if mode == "evaluate":
        data.mkdir(parents=True)
    flags = ["--keep-intermediates"] if custom and mode != "check" else []
    for name in LAUNCHERS:
        result = subprocess.run(
            ["bash", str(SCRIPTS / name), mode, str(tmp_path / "out"), *flags],
            env=installed, text=True, capture_output=True, check=True,
        )
        args = result.stdout.splitlines()
        assert args.count("--keep-intermediates") == len(flags)
        assert args[0] == str(prefix / "bin/python")
        assert args[args.index("reconstruct") - 1] == str(prefix / "bin/cog4d")
        assert args[args.index("--main-env") + 1] == str(prefix if custom else runtime / "main")
        assert args[args.index("--sam3d-env") + 1] == str(runtime / "sam3d")
        assert args[args.index("--backends") + 1] == str(work / "backends")
        assert args[args.index("--weights") + 1] == installed.get("WEIGHTS", str(work / "weights"))
        assert args.count(str(data)) == (2 if mode == "evaluate" else 0)


@pytest.mark.parametrize("missing", ["SENSOR", "CONDA_PREFIX", "ready", "main/bin/python", "sam3d/bin/python"])
def test_incomplete_install(tmp_path: Path, installed: dict[str, str], missing: str) -> None:
    if missing in installed:
        del installed[missing]
    else:
        path = Path(installed["CONDA_PREFIX"]) / ".cog4d" / missing
        if missing == "sam3d/bin/python":
            path.chmod(0o644)
        else:
            path.unlink()
    result = subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "check", str(tmp_path / "out")],
        env=installed, text=True, capture_output=True, check=False,
    )
    assert result.returncode != 0
    assert not result.stdout
    assert missing in result.stderr
    if missing != "SENSOR":
        assert "bash scripts/install.sh" in result.stderr


def test_managed_launch_ignores_external_python_settings(tmp_path: Path, installed: dict[str, str]) -> None:
    installed.update(PYTHONPATH="/other/packages", PYTHONHOME="/other", PYTHONOPTIMIZE="1")
    cli = Path(installed["CONDA_PREFIX"]) / "bin/cog4d"
    cli.write_text(
        '#!/bin/sh\n'
        'test -z "$PYTHONPATH$PYTHONHOME$PYTHONOPTIMIZE" && test "$PYTHONNOUSERSITE" = 1\n'
    )
    subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "check", str(tmp_path / "out")],
        env=installed, text=True, capture_output=True, check=True,
    )


@pytest.mark.parametrize("trial", [1, 2, 3])
def test_score_saved_trial_without_models(
    tmp_path: Path, installed: dict[str, str], trial: int
) -> None:
    run = tmp_path / "saved run"
    predictions = run / "multi_object" / "driver" / f"r{trial}"
    predictions.mkdir(parents=True)
    (predictions / "fixed_R.json").touch()
    data = tmp_path / "cog4d-run" / "multi-object-eval"
    data.mkdir(parents=True)
    flags = [] if trial == 1 else ["--trial", str(trial), "--check-only"]
    result = subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "score", str(run), *flags],
        cwd=tmp_path, env=installed, text=True, capture_output=True, check=True,
    )
    args = result.stdout.splitlines()
    assert args[2] == str(Path(installed["CONDA_PREFIX"]) / ".cog4d/sam3d/bin/python")
    assert Path(args[4]).resolve() == SCRIPTS.parent / "benchmark/evaluate.py"
    assert args[5:] == [
        str(predictions), "--sensor", installed["SENSOR"],
        *(["--check-only"] if flags else []), "--resources", str(data),
    ]
    assert "reconstruct" not in args


def test_score_rejects_ambiguous_results(tmp_path: Path, installed: dict[str, str]) -> None:
    (tmp_path / "cog4d-run/multi-object-eval").mkdir(parents=True)
    for folder in ("first", "second"):
        trial = tmp_path / "multi_object" / folder / "r1"
        trial.mkdir(parents=True)
        (trial / "fixed_R.json").touch()
    result = subprocess.run(
        ["bash", str(SCRIPTS / LAUNCHERS[0]), "score", str(tmp_path)],
        env=installed, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 2
    assert "Expected one completed trial" in result.stderr
    assert not result.stdout
