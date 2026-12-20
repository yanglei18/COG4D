"""Recover only completed foundation scenes from an interrupted G49-A trial."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .g49_bundle import digest
from .g49_parallel import SCENES

# Worker caches (including sandbox-only DINO links) have no scene data.
_LATER = {
    "full",
    "correspondences",
    "correspondence_manifest.json",
    "cache",
    "tmp",
    "home",
}


def _profile(scene: str) -> tuple[str, str, str]:
    # Frozen raw/start.sh, before the later geometry worker switches versions.
    if scene == "multi_obj_ball":
        return "v1", ".", "full_reproducible_completion"
    if scene in ("ball", "pan"):
        return "recover", "recovery_v2", "full_reference_recovery"
    return "d12", "dense12", "full_low_memory"


def _verified(base: Path, scene: str, row: dict, frozen: dict) -> bool:
    tag, version, profile = _profile(scene)
    name = f"{scene}_{tag}"
    # raw/front.py pins RGB and prompts. The archived sequence embeds absolute paths.
    pins = ("signal", "frames", "query_sha", "input_rgb_hashes")
    if row.get("run") != name or any(row.get(k) != frozen[k] for k in pins):
        return False
    folder = base / "runs" / name
    root = folder / "run"
    inputs = base / "inputs" / scene
    for path in (inputs, folder):
        if path.is_symlink():
            return False
        for parent, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if d not in _LATER]
            if any(
                (Path(parent) / f).is_symlink() for f in dirs + files if f not in _LATER
            ):
                return False
    if (folder / "status").read_text().strip() != "0":
        return False
    full = root / "full_run_manifest.json"
    if digest(full) != row["manifest_hash"]:
        return False
    meta = json.loads(full.read_bytes())
    run = json.loads((root / "run_manifest.json").read_bytes())
    receipt = json.loads((root / "run_complete.json").read_bytes())
    expected = {
        "schema_version": "g50_foundation_only",
        "stage": "foundation_only",
        "scene": scene,
        "version": version,
        "profile": profile,
        "seed": 0,
        "rgb": row["input_rgb_hashes"],
        "foundation_sha": digest(root / "run_manifest.json"),
        "foundation_run_manifest": run,
        "inputs": {k: v for k, v in row.items() if k != "manifest_hash"},
    }
    return (
        all(meta.get(k) == v for k, v in expected.items())
        and receipt["status"] == "success"
        and receipt["run_manifest_sha256"] == meta["foundation_sha"]
        and run["verifier"]["success"] is True
        and run["counts"]["tracks"] == row["n_tracks"]
        and run["counts"]["completion_successes"] > 0
        and all(
            (root / name).is_dir()
            for name in ("decomposition", "objects", "background")
        )
        and digest(root / "scene_decomposition.json")
        == run["decomposition_manifest"]["sha256"]
        and digest(root / "geometry_manifest.json") == row["geometry_manifest"]
        and digest(root / "track_manifest.json") == row["track_manifest"]
        and digest(root / "completion_manifest.json") == row["completion_hash"]
        and all(
            digest(path / "sequence_manifest.json") == row["sequence_sha"]
            and digest(path / "object_queries.json") == row["query_sha"]
            for path in (inputs, root / "inputs")
        )
    )


def _stage(source: str, target: str) -> None:
    # Keep mutable metadata independent from the backup.
    if source.endswith((".npy", ".ply")) or os.stat(source).st_size > 64 << 20:
        os.link(source, target)
    else:
        shutil.copyfile(source, target)


def recover_scenes(code: Path, trial: Path, backup: Path) -> tuple[str, ...]:
    """Stage read-only foundation artifacts using hard links before moving the trial."""
    if backup.exists() or backup.is_symlink():
        raise FileExistsError(backup)
    base = trial / "round3"
    index = base / "seven.json"
    if not trial.is_dir() or any(
        p.is_symlink()
        for p in (
            trial,
            base,
            index,
            base / "runs",
            base / "inputs",
        )
    ):
        raise ValueError(f"Unsafe trial layout: {trial}")
    frozen = json.loads((code / "round3/seven.json").read_bytes())["scenes"]
    rows = json.loads(index.read_bytes())["scenes"] if index.exists() else {}
    keep = {}
    for scene in SCENES:
        if scene in rows:
            try:
                if _verified(base, scene, rows[scene], frozen[scene]):
                    keep[scene] = rows[scene]
            except (FileNotFoundError, KeyError, ValueError):
                continue  # Partial or stale output. The launcher will rebuild it.

    with TemporaryDirectory(dir=trial.parent) as tmp:
        staged = Path(tmp) / trial.name
        dest = staged / "round3"
        dest.mkdir(parents=True)
        for scene, row in keep.items():
            for rel in (Path("inputs") / scene, Path("runs") / row["run"]):
                shutil.copytree(
                    base / rel,
                    dest / rel,
                    copy_function=_stage,
                    ignore=shutil.ignore_patterns(*_LATER),
                )
        (dest / "seven.json").write_text(json.dumps({"scenes": keep}))
        trial.rename(backup)
        try:
            staged.rename(trial)
        except OSError:
            backup.rename(trial)
            raise
    return tuple(keep)
