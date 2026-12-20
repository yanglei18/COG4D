"""CPU-only recovery tests following the frozen raw/front.py record layout."""

import json
from pathlib import Path

import pytest

from cog4d.runtime.g49_bundle import digest
from cog4d.runtime.g49_scenes import recover_scenes


def _write(path: Path, data: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return digest(path)


@pytest.fixture
def paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    code, trial, backup = (tmp_path / name for name in ("code", "r1", "backup"))
    base = trial / "round3"
    rows, pins = {}, {}
    for scene in ("pan", "ball"):
        folder = base / "runs" / f"{scene}_recover"
        root = folder / "run"
        for path in (base / "inputs" / scene, root / "inputs"):
            seq = _write(path / "sequence_manifest.json", {"scene": scene})
            query = _write(path / "object_queries.json", {"id": scene})
        pins[scene] = {
            "signal": "cam1",
            "frames": 1,
            "input_rgb_hashes": ["abc"],
            "sequence_sha": seq,
            "query_sha": query,
        }
        for name in ("decomposition", "objects", "background"):
            (root / name).mkdir()
        (root / "objects/mesh.ply").write_bytes(b"ply")
        run = {
            "verifier": {"success": True},
            "counts": {"tracks": 1, "completion_successes": 1},
            "decomposition_manifest": {
                "sha256": _write(root / "scene_decomposition.json", {})
            },
        }
        row = dict(
            pins[scene],
            run=folder.name,
            n_tracks=1,
            geometry_manifest=_write(root / "geometry_manifest.json", {}),
            track_manifest=_write(root / "track_manifest.json", {}),
            completion_hash=_write(root / "completion_manifest.json", {}),
        )
        meta = {
            "schema_version": "g50_foundation_only",
            "stage": "foundation_only",
            "scene": scene,
            "seed": 0,
            "version": "recovery_v2",
            "profile": "full_reference_recovery",
            "rgb": ["abc"],
            "inputs": row,
            "foundation_run_manifest": run,
            "foundation_sha": _write(root / "run_manifest.json", run),
        }
        rows[scene] = dict(
            row, manifest_hash=_write(root / "full_run_manifest.json", meta)
        )
        _write(
            root / "run_complete.json",
            {"status": "success", "run_manifest_sha256": meta["foundation_sha"]},
        )
        (folder / "status").write_text("0\n")
    _write(code / "round3/seven.json", {"scenes": pins})
    _write(base / "seven.json", {"scenes": rows})
    return code, trial, backup


def test_restore_only_frontend(paths):
    code, trial, backup = paths
    folder = Path("round3/runs/ball_recover")
    later = ("full/status", "run/correspondences/a", "run/correspondence_manifest.json")
    for name in later:
        _write(trial / folder / name, {})
    (trial / folder / "full/link").symlink_to(code)
    hub = trial / folder / "cache/torch/hub/checkpoints"
    hub.mkdir(parents=True)
    (hub / "model.pth").symlink_to("/opt/backend/data/models/dinov2/model.pth")
    frozen = code / "round3/seven.json"
    data = json.loads(frozen.read_bytes())
    data["scenes"]["ball"]["sequence_sha"] = "older-absolute-rgb-path"
    _write(frozen, data)
    assert recover_scenes(code, trial, backup) == ("ball", "pan")
    assert not (trial / folder / "cache").exists()
    assert (backup / folder / "cache/torch/hub/checkpoints/model.pth").is_symlink()
    for name in later:
        assert (backup / folder / name).exists()
        assert not (trial / folder / name).exists()
    mesh = folder / "run/objects/mesh.ply"
    assert (trial / mesh).samefile(backup / mesh)
    query = Path("round3/inputs/ball/object_queries.json")
    assert (trial / query).read_bytes() == (backup / query).read_bytes()
    assert not (trial / query).samefile(backup / query)


@pytest.mark.parametrize(
    "bad", ["status", "geometry", "symlink", "seed", "rgb", "input", "run"]
)
def test_stale_scene_is_rebuilt(paths, bad):
    code, trial, backup = paths
    folder = trial / "round3/runs/ball_recover"
    if bad == "status":
        (folder / "status").write_text("1")
    elif bad in ("input", "run"):
        src = trial / "round3/inputs/ball" if bad == "input" else folder / "run/inputs"
        (src / "sequence_manifest.json").write_text("changed")
    elif bad == "geometry":
        (folder / "run/geometry_manifest.json").write_text("changed")
    elif bad == "symlink":
        (folder / "link").symlink_to(code)
    elif bad == "seed":
        full = folder / "run/full_run_manifest.json"
        index = trial / "round3/seven.json"
        data = json.loads(index.read_bytes())
        data["scenes"]["ball"]["manifest_hash"] = _write(
            full, dict(json.loads(full.read_bytes()), seed=42)
        )
        _write(index, data)
    else:
        frozen = code / "round3/seven.json"
        data = json.loads(frozen.read_bytes())
        data["scenes"]["ball"]["input_rgb_hashes"] = ["changed"]
        _write(frozen, data)
    assert recover_scenes(code, trial, backup) == ("pan",)
    assert list(json.loads((trial / "round3/seven.json").read_bytes())["scenes"]) == [
        "pan"
    ]
    assert not folder.exists() and not (trial / "round3/inputs/ball").exists()
    assert (backup / "round3/runs/ball_recover").is_dir()


def test_existing_backup_blocks_recovery(paths):
    code, trial, backup = paths
    backup.mkdir()
    with pytest.raises(FileExistsError):
        recover_scenes(code, trial, backup)
    assert (trial / "round3/seven.json").exists()
