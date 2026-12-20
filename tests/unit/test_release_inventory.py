"""A valid archive must not hide missing files in the public checkout."""

import json
import runpy
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_runtime_pin_updates_are_scoped(tmp_path: Path) -> None:
    script = ROOT / "scripts/verify_release.py"
    (tmp_path / "scripts").mkdir()
    copy = tmp_path / "scripts/verify_release.py"
    shutil.copyfile(script, copy)
    for name in ("benchmark", "results", "multi_object"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    shutil.copytree(ROOT / "configs/multi-object", tmp_path / "configs/multi-object")
    shutil.copytree(ROOT / "src", tmp_path / "src")
    verify = runpy.run_path(str(copy))["main"]
    pins = tmp_path / "configs/multi-object/runtime-updates.json"
    old = json.loads(pins.read_bytes())
    name = "cog4d/runtime/multi_object_spec.py"
    with (tmp_path / "src" / name).open("a") as stream:
        stream.write("\n# test edit\n")
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        verify()
    verify(update_runtime_pins=True)
    new = json.loads(pins.read_bytes())
    assert new["files"][name] != old["files"][name]
    old["files"][name] = new["files"][name]
    assert old == new
    verify()
    (tmp_path / "src/cog4d/runtime/g49-a.tar.gz").write_bytes(b"damaged")
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        verify(update_runtime_pins=True)
    assert new == json.loads(pins.read_bytes())


def test_public_worker_inventory(tmp_path: Path) -> None:
    verify = runpy.run_path(str(ROOT / "multi_object/check.py"))["verify_local"]
    extract = runpy.run_path(str(ROOT / "src/cog4d/runtime/g49_bundle.py"))["extract"]
    code = extract(tmp_path / "snapshot")
    here = tmp_path / "multi_object"
    shutil.copytree(ROOT / "multi_object", here, symlinks=True)
    for name in ("benchmark", "scripts"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    verify(here, code)

    shape = here / "workers/goal46_20261216/shape"
    saved = shape.rename(tmp_path / "shape")
    with pytest.raises(ValueError, match="Missing renderer output directory"):
        verify(here, code)
    saved.rename(shape)

    for name in (
        "workers/goal50_20261216/evaluation/score.py",
        "workers/round3/src/cog4d/grounding/optimizer.py",
        "frames.json",
        "build_renderer.py",
    ):
        path = here / name
        moved = path.rename(tmp_path / "missing")
        with pytest.raises(FileNotFoundError) as exc:
            verify(here, code)
        assert exc.value.filename == str(path)
        moved.rename(path)

    scorer = here / "workers/goal50_20261216/evaluation/score.py"
    scorer.write_text("# modified")
    with pytest.raises(ValueError, match="Source differs.*score.py"):
        verify(here, code)
