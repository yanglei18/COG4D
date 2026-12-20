import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

from cog4d.runtime.g49_bundle import _stage_dino


def _loader(native: Path):
    patch = Path(__file__).parents[2] / "patches/sam-3d-objects/multi-object.patch"
    added = "\n".join(
        line[1:] for line in patch.read_text().splitlines() if line.startswith("+")
    )
    start = added.index(
        "            try:\n                self.backbone = torch.hub.load("
    )
    end = added.index("            except Exception as load_exc:", start)
    path = native / "sam-3d-objects/sam3d_objects/model/backbone/dit/embedder/dino.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "def load(self, torch, repo_path, dino_model, weights_path, **backbone_kwargs):\n"
        + added[start:end]
        + "            except Exception:\n                raise\n"
    )
    _stage_dino(native)
    return runpy.run_path(str(path), init_globals={"Path": Path})["load"]


def test_local_dino_loading(tmp_path):
    load = _loader(tmp_path)
    model, torch = Mock(), Mock()
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"checkpoint")
    torch.hub.get_dir.return_value = str(tmp_path / "hub")
    cached = tmp_path / "hub/checkpoints/weights.pth"
    load(model, torch, tmp_path, "dinov2_vitl14_reg", weights, img_size=518)
    torch.hub.load.assert_called_once_with(
        repo_or_dir=str(tmp_path),
        model="dinov2_vitl14_reg",
        source="local",
        verbose=False,
        weights=str(weights),
        img_size=518,
    )
    assert cached.is_symlink() and cached.samefile(weights)
    load(model, torch, tmp_path, "test", weights)
    cached.unlink()
    torch.reset_mock()
    load(model, torch, tmp_path, "test", weights, pretrained=False)
    assert not cached.exists()
    cached.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="Conflicting"):
        load(model, torch, tmp_path, "test", weights)
    assert cached.read_bytes() == b"other"
    torch.hub.load.assert_called_once()
    with pytest.raises(ValueError, match="exactly one"):
        _stage_dino(tmp_path)
