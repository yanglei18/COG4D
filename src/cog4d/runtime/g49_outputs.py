"""Publish portable Multi-Object trials without changing any scorer inputs."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import g49_bundle as bundle
from .g49_parallel import SCENES
from .g49_resume import verify_predictions

_DEPTH = Path("goal18_20261215/depth")
_CAMERA_KEYS = (
    "frame_id",
    "frame_index",
    "t_world_from_camera",
    "coordinate",
    "source_resolution",
    "processed_resolution",
)


def _file(root: Path, name: str | Path) -> Path:
    path = root / name
    if (
        Path(name).is_absolute()
        or not path.is_relative_to(root)
        or path.resolve() != path
        or not path.is_file()
    ):
        raise ValueError(f"Unsafe or missing output: {path}")
    return path


def _read(root: Path, name: str, expected: str | None = None) -> dict:
    path = _file(root, name)
    if expected is not None and bundle.digest(path) != expected:
        raise ValueError(f"Invalid output checksum: {path}")
    return json.loads(path.read_bytes())


def _link(source: Path, target: Path) -> None:
    # Source and destination live under the same output directory. Do not
    # duplicate a large background or rewrite PLY/NPZ representations.
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)


def _scene(trial: Path, dest: Path, scene: str, entry: dict, frozen: dict) -> dict:
    if any(entry[k] != frozen[k] for k in ("frames", "input_rgb_hashes", "query_sha")):
        raise ValueError(f"Unexpected inputs for {scene}")
    name = entry["run"]
    if not name.startswith(scene + "_") or Path(name).name != name:
        raise ValueError(f"Invalid scene folder: {name}")
    run = trial / "round3/runs" / name / "run"
    meta = _read(run, "full_run_manifest.json", entry["manifest_hash"])
    manifest = _read(run, "run_manifest.json", meta["foundation_sha"])
    decomposition = _read(
        run, "scene_decomposition.json", manifest["decomposition_manifest"]["sha256"]
    )
    bg = decomposition["unowned_observed_environment"]
    _link(_file(run, bg["path"]), dest / "background.ply")
    geometry = _read(run, "geometry_manifest.json", entry["geometry_manifest"])
    inputs = _read(run, "inputs/sequence_manifest.json", entry["sequence_sha"])
    frames = []
    for geo, rgb in zip(geometry["frames"], inputs["frames"], strict=True):
        if any(geo[k] != rgb[k] for k in ("frame_id", "frame_index")):
            raise ValueError(f"Camera frame mismatch in {scene}")
        frame = {k: geo[k] for k in _CAMERA_KEYS}
        frame.update(camera_id=rgb["camera_id"], timestamp=rgb.get("timestamp"))
        frames.append(frame)
    if len(frames) != frozen["frames"]:
        raise ValueError(f"Incomplete cameras for {scene}")
    camera = dest / "camera.json"
    camera.write_text(json.dumps({"frames": frames}) + "\n")
    return {
        "background": dict(bg, path="background.ply"),
        "camera_sha256": bundle.digest(camera),
        "frames": len(frames),
    }


def verify(trial: Path) -> None:
    """Validate the published files independently of the worker scratch tree."""
    rows = verify_predictions(trial)
    index = _read(trial, "outputs.json")
    for scene in SCENES:
        info = index["sequences"][scene]
        base = trial / "sequences" / scene
        if bundle.digest(_file(base, "background.ply")) != info["background"]["sha256"]:
            raise ValueError(f"Invalid background for {scene}")
        camera = _read(base, "camera.json", info["camera_sha256"])
        if len(camera["frames"]) != info["frames"]:
            raise ValueError(f"Invalid frame count for {scene}")
        tracks = _read(base, "trajectories.json", info["trajectories_sha256"])
        expected = [r for r in rows if r["s"] == scene]
        for obj, original in zip(tracks["objects"], expected, strict=True):
            alias = _file(base, obj["path"])
            if dict(obj, path=original["path"]) != original:
                raise ValueError(f"Invalid trajectory for {scene}")
            if (
                not alias.samefile(trial / original["path"])
                and bundle.digest(alias) != original["mesh"]
            ):
                raise ValueError(f"Invalid object mesh for {scene}")


def publish(code: Path, trial: Path, target: Path) -> None:
    """Build a trial beside its destination, then expose it in one rename."""
    if target.resolve() != target or target.exists() or trial.resolve() != trial:
        raise ValueError(f"Unsafe trial destination: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=trial.parent, prefix=".publish-") as tmp:
        stage = Path(tmp) / target.name
        fixed = _read(trial, "fixed_R.json")
        names = [
            Path("fixed_R.json"),
            Path("predictions.done"),
            _DEPTH / "lock.json",
            *(_DEPTH / f"{scene}.npz" for scene in SCENES),
            *(Path(row["path"]) for row in fixed["rows"]),
        ]
        for name in dict.fromkeys(names):
            _link(_file(trial, name), stage / name)
        frozen = _read(code, "round3/seven.json")["scenes"]
        entries = _read(trial, "round3/seven.json")["scenes"]
        records = {}
        for scene in SCENES:
            dest = stage / "sequences" / scene
            info = _scene(trial, dest, scene, entries[scene], frozen[scene])
            objects = []
            for row in fixed["rows"]:
                if row["s"] == scene:
                    alias = f"objects/{len(objects):02d}.ply"
                    _link(stage / row["path"], dest / alias)
                    objects.append(dict(row, path=alias))
            tracks = dest / "trajectories.json"
            tracks.write_text(json.dumps({"objects": objects}) + "\n")
            records[scene] = dict(info, trajectories_sha256=bundle.digest(tracks))
        for pattern in ("predictions.log", "steps/*.log"):
            for path in trial.glob(pattern):
                rel = path.relative_to(trial)
                _link(_file(trial, rel), stage / rel)
        (stage / "outputs.json").write_text(
            json.dumps({"sequences": records}, indent=2) + "\n"
        )
        verify(stage)
        stage.rename(target)


def check_workspace(root: Path) -> None:
    """Only the private tree created for this particular run may be reclaimed."""
    marker = _file(root, ".work/multi_object/.compact")
    if marker.read_text().strip() != bundle.digest(_file(root, "manifest.json")):
        raise ValueError(f"Unrecognized private workspace: {root}")


def release_trial(root: Path, trial: str) -> None:
    check_workspace(root)
    driver = root / ".work/multi_object" / bundle.DRIVER
    if trial not in ("r1", "r2", "r3") or driver.resolve() != driver:
        raise ValueError("Unsafe trial directory")
    for path in (driver / trial, driver / ".g50-npy", driver / ".g50-large"):
        if path.exists():
            shutil.rmtree(path)
