"""Candidate observation sharing at the resident MASt3R request boundary."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cog4d.correspondence.rendering import _crop_grid
from cog4d.pipeline import correspondence_stage as stage
from cog4d.runtime.g49_match import _pair_io


def _candidate(root: Path, index: int, changed: bool = False):
    rgb = np.full((8, 10, 3), 125, dtype=np.uint8)
    mask = np.ones((8, 10), dtype=bool)
    if changed:
        mask[3, 3] = False
    candidate = SimpleNamespace(
        candidate_index=index,
        pixel_grid=_crop_grid(source_width=10, source_height=8, crop_box=(1, 1, 9, 7)),
        placement=SimpleNamespace(
            scale=1.0, rotation=np.eye(3), translation=np.zeros(3)
        ),
        image=rgb[1:7, 1:9],
        validity=mask[1:7, 1:9],
        point_index=np.zeros((6, 8), dtype=np.int32),
    )
    return stage._materialize_pair_match(
        sequence_id="sequence",
        track_id=1,
        track_uid="track",
        frame_id="frame",
        frame_index=0,
        timestamp_seconds=0.0,
        observation_confidence=1.0,
        rgb=rgb,
        source_mask=mask,
        scene_validity=mask,
        scene=None,
        completed=None,
        candidate=candidate,
        canonical_points=np.zeros((1, 3)),
        placement_source="legacy_extent_center_v1",
        pose_cue_sha256=None,
        retry=False,
        output_root=root,
    ).request.to_dict()


def test_candidate_requests_and_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    full, compact = tmp_path / "full", tmp_path / "compact"
    originals = stage.png_artifact, stage.array_artifact
    monkeypatch.setenv("COG4D_KEEP_INTERMEDIATES", "1")
    with _pair_io():
        assert (stage.png_artifact, stage.array_artifact) == originals
        expected = [_candidate(full, i) for i in range(3)]
        changed = _candidate(full, 3, changed=True)
    monkeypatch.delenv("COG4D_KEEP_INTERMEDIATES")
    with _pair_io():
        assert [_candidate(compact, i) for i in range(3)] == expected
        for file in full.rglob("*"):
            if not file.is_file() or file.parent.name == "candidate_003":
                continue
            target = compact / file.relative_to(full)
            assert target.read_bytes() == file.read_bytes()
            shared = file.name in {"observation.png", "observation_mask.npy"}
            assert target.stat().st_nlink == (3 if shared else 1)
            if shared:
                assert not target.stat().st_mode & 0o222
        assert _candidate(compact, 3, changed=True) == changed
        # Replacing a linked path must leave both siblings intact.
        _candidate(compact, 1, changed=True)
        for req in (expected[0], expected[2], changed):
            for key in ("observation_image", "observation_mask"):
                path = req[key]["path"]
                assert (compact / path).read_bytes() == (full / path).read_bytes()
    assert (stage.png_artifact, stage.array_artifact) == originals


def test_no_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def unavailable(*args):
        raise OSError("hard links unavailable")

    monkeypatch.delenv("COG4D_KEEP_INTERMEDIATES", raising=False)
    monkeypatch.setattr(Path, "hardlink_to", unavailable)
    expected = _candidate(tmp_path / "original", 1)
    with _pair_io():
        _candidate(tmp_path, 0)
        assert _candidate(tmp_path, 1) == expected
