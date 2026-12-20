"""A valid archive must not hide missing files in the public checkout."""

import runpy
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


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
