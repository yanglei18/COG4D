"""Restart the Multi-Object launcher only at reproducible worker boundaries."""

import json
import os
import shlex
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import g49_bundle as bundle
from . import g49_schedule as schedule
from . import multi_object_spec as spec
from .g49_scenes import recover_scenes


@contextmanager
def exclusive(root: Path):
    import fcntl

    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Run already active: {root}") from exc
        yield
    finally:
        os.close(fd)


def _local(path: Path) -> Path:
    if path.resolve() != path:
        raise ValueError(f"Unexpected symlink in run: {path}")
    return path


def runtime(
    root: Path, sources: Path, gpus: str, batch: int | None
) -> tuple[str, dict]:
    """Compare saved scripts with a clean extraction before executing any of them."""
    with TemporaryDirectory() as tmp:
        staged = Path(tmp) / "run"
        code = bundle.extract(staged)
        scheduler = schedule.install(code, gpus, batch)
        for folder in (code, staged / "benchmark"):
            for source in folder.rglob("*"):
                if source.is_file():
                    actual = _local(root / source.relative_to(staged))
                    if bundle.digest(source) != bundle.digest(actual):
                        raise ValueError(f"Run source changed: {actual}")
        revision = bundle.stage_backends(staged, sources)
    native = _local(root / "native")
    if bundle.git(native, "rev-parse", "HEAD") != revision or bundle.git(
        native, "status", "--porcelain"
    ):
        raise ValueError("Run backend snapshot changed")
    return revision, scheduler


def verify_manifest(
    root: Path, current: dict, *, workspace: Path | None = None
) -> None:
    saved = json.loads(_local(root / "manifest.json").read_bytes())
    changed = sorted(
        k for k in current.keys() | saved.keys() if current.get(k) != saved.get(k)
    )
    if changed or current.keys() != saved.keys():
        raise ValueError(f"Resume requires the original run settings: {changed}")
    receipt = _local(
        (workspace or root) / "multi_object" / spec.RENDERER.with_suffix(".sha256")
    )
    if receipt.read_text().strip() != current["renderer"]:
        raise ValueError("Renderer receipt mismatch")


def _backup(root: Path, name: str) -> Path:
    folder = _local(root / ".interrupted")
    folder.mkdir(mode=0o700, exist_ok=True)
    return folder / f"{name}-{uuid4().hex}"


def verify_predictions(trial: Path) -> list[dict]:
    fixed = _local(trial / "fixed_R.json")
    expected = (
        f"{bundle.digest(fixed)}  /opt/cog4d/{bundle.DRIVER}/{trial.name}/fixed_R.json"
    )
    if _local(trial / "predictions.done").read_text().strip() != expected:
        raise ValueError(f"Prediction checksum mismatch in {trial}")
    data = json.loads(fixed.read_bytes())
    rows = data["rows"]
    if (
        data["stage"] != "G43+guided_to_fixed_R"
        or len(rows) != len(spec.MATCH_SLOTS)
        or sum(len(row["poses"]) for row in rows) != spec.PREDICTED_POSES
        or len({(row["s"], row["u"]) for row in rows}) != len(rows)
        or {row["s"] for row in rows} != set(spec.SCENES)
    ):
        raise ValueError(f"Incomplete prediction manifest in {trial}")
    for row in rows:
        mesh = _local(trial / row["path"])
        if not mesh.is_relative_to(trial) or bundle.digest(mesh) != row["mesh"]:
            raise ValueError(f"Invalid prediction mesh: {mesh}")
    # SG uses the saved static point sets even when all moving meshes are valid.
    depth = _local(trial / spec.STATIC_DEPTH)
    records = json.loads(_local(depth / "lock.json").read_bytes())["scenes"]
    for scene in spec.SCENES:
        if bundle.digest(_local(depth / f"{scene}.npz")) != records[scene]["hash"]:
            raise ValueError(f"Invalid static geometry: {scene}")
    return rows


def _retry_matches(root: Path, trial: Path) -> bool:
    """Keep successful slots for the frozen matcher's own hash checks."""
    if (
        not _local(trial / "steps/bridge.ok").is_file()
        or (trial / spec.LIFT_INPUTS).exists()
    ):
        return False
    failed = []
    started = False
    for slot in spec.MATCH_SLOTS:
        stage = _local(trial / spec.match_stage(slot))
        folder = _local(stage / "match")
        prefix = f"m{slot}a"
        status = _local(folder / f"{prefix}.status")
        if status.exists() and status.read_text().strip() == "0":
            started = True
            # The fit worker opens points with "xb" before writing its JSON.
            # A direct fit writes its prediction before the driver's receipt.
            points = _local(stage / f"fit/points_fresh{slot}.npz")
            fit = _local(stage / f"fit/pred_fresh{slot}.json")
            direct = _local(stage / f"direct/pred_fresh{slot}.json")
            receipt = _local(stage / f"direct/fresh{slot}.status")
            if points.exists() and not fit.exists():
                failed.append(points)
            if not receipt.exists() and direct.exists():
                failed.append(direct)
            continue
        if (stage / f"fit/fresh{slot}.json").exists():
            raise ValueError(f"Fit without a successful match: {slot}")
        for suffix in ("", ".status", ".cards", "-tmp", "-cache", "-home", "-workers"):
            path = _local(folder / (prefix + suffix))
            if path.exists():
                failed.append(path)
    if not started and not failed:
        return False
    if failed:
        backup = _backup(root, trial.name + "-matches")
        backup.mkdir()
        for path in failed:
            path.rename(backup / path.name)
    return True


def _solve_command(code: Path, trial: str) -> list[str]:
    # Use the original environment, locks and final checksum. Re-enter after
    # the non-idempotent swap, rechecking all inputs before slot dispatch.
    driver = code / bundle.DRIVER
    command = schedule.resume_command(code, trial, spec.SCENES)
    solve = (driver / "lineage/parallel.sh").read_text()
    solve = schedule._between(solve, "step setup\n", "step check\n", "")
    after = (driver / "parallel_after.sh").read_text()
    after = schedule._between(
        after, "g6=$T/", "stamp solve bash lineage/parallel.sh", ""
    )
    after = schedule._once(
        after,
        "bash lineage/parallel.sh",
        f"bash -c {shlex.quote(solve)} lineage/parallel.sh",
    )
    command[2] = schedule._once(
        command[2],
        'bash parallel_after.sh "$trial" 2>&1 | tee',
        f'bash -c {shlex.quote(after)} parallel_after.sh "$trial" 2>&1 | tee -a',
    )
    return command


def prediction_command(code: Path, trial: Path) -> list[str] | None:
    if not _local(trial).exists():
        return ["bash", "parallel_predict.sh", trial.name]
    if _local(trial / "predictions.done").exists():
        verify_predictions(trial)
        print(f"{trial.name}: verified saved predictions", flush=True)
        return None
    if (
        (trial / "evaluation").exists()
        or (trial / "fixed_R.json").exists()
        or (trial / "steps/solve.ok").exists()
    ):
        raise ValueError(
            f"Missing completion receipt for existing predictions: {trial}"
        )
    if _retry_matches(code.parent, trial):
        print(f"{trial.name}: resuming final matching and fitting", flush=True)
        return _solve_command(code, trial.name)
    completed = recover_scenes(code, trial, _backup(code.parent, trial.name))
    print(
        f"{trial.name}: reusing {len(completed)} of {len(spec.SCENES)} RGB scenes",
        flush=True,
    )
    return schedule.resume_command(code, trial.name, completed)


def needs_evaluation(root: Path, trial: Path) -> bool:
    folder = _local(trial / "evaluation")
    if _local(folder / "scores.json").is_file():
        return False  # summarize() checks the score contents and prediction hash.
    if folder.exists():
        folder.rename(_backup(root, trial.name + "-evaluation"))
    return True
