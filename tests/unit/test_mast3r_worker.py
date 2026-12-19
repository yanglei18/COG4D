"""CPU-only tests for MASt3R worker batch lifetime and filtering."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from cog4d.workers import mast3r_worker as mast3r_worker_module


def _artifact(path: Path) -> dict[str, object]:
    return {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _request(root: Path, *, frame_id: str, mask_value: bool) -> dict[str, object]:
    observation = root / "observation.png"
    rendering = root / "rendering.png"
    observation_mask = root / f"observation_mask_{frame_id}.npy"
    rendering_validity = root / f"rendering_validity_{frame_id}.npy"
    Image.new("RGB", (8, 6), color=(20, 40, 60)).save(observation)
    Image.new("RGB", (10, 4), color=(80, 100, 120)).save(rendering)
    np.save(observation_mask, np.full((6, 8), mask_value, dtype=np.bool_))
    validity = np.ones((4, 10), dtype=np.bool_)
    validity[-1, -1] = False
    np.save(rendering_validity, validity)
    observation_grid = {
        "processed_resolution": [8, 6],
        "pixel_center_convention": "integer_centers",
        "pixel_index_convention": "zero_based_xy",
    }
    rendering_grid = {
        "processed_resolution": [10, 4],
        "pixel_center_convention": "integer_centers",
        "pixel_index_convention": "zero_based_xy",
    }
    return {
        "sequence_id": "sequence_a",
        "track_uid": "track_a",
        "frame_id": frame_id,
        "frame_index": int(frame_id),
        "candidate_index": 0,
        "observation_image": _artifact(observation),
        "rendering_image": _artifact(rendering),
        "observation_grid": observation_grid,
        "rendering_grid": rendering_grid,
        "observation_mask": _artifact(observation_mask),
        "rendering_validity": _artifact(rendering_validity),
    }


def test_worker_prepares_matcher_once_for_batch_and_keeps_support_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_request = _request(tmp_path, frame_id="1", mask_value=True)
    second_request = _request(tmp_path, frame_id="2", mask_value=False)
    matcher = object()
    prepare_calls: list[tuple[Path, Path, str]] = []
    match_calls: list[object] = []

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    class FakeTorch:
        cuda = FakeCuda()

    def fake_prepare(repo: Path, checkpoint: Path, device: str) -> object:
        prepare_calls.append((repo, checkpoint, device))
        return matcher

    def fake_matches(
        observation_image: np.ndarray,
        rendering_image: np.ndarray,
        prepared_matcher: object,
        **options: Any,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], np.ndarray]:
        assert observation_image.shape == (6, 8, 3)
        assert rendering_image.shape == (4, 10, 3)
        assert prepared_matcher is matcher
        assert options == {
            "max_side": 512,
            "nn_subsample": 4,
            "nn_block_size": 0,
        }
        match_calls.append(prepared_matcher)
        points = np.asarray([[0.0, 0.0], [31.0, 15.0]], dtype=np.float64)
        return points, points.copy(), (32, 16), np.asarray([1.0, 2.0])

    monkeypatch.setattr(
        mast3r_worker_module,
        "_load_mast3r_runtime",
        lambda: (FakeTorch, fake_prepare, fake_matches),
    )
    result = mast3r_worker_module.run(
        {
            "requests": [first_request, second_request],
            "artifact_root": str(tmp_path),
            "mast3r_repo": str(tmp_path / "mast3r_repo"),
            "checkpoint_path": str(tmp_path / "mast3r.pth"),
            "device": "cpu",
            "backend": {"name": "mast3r"},
            "payload_schema_version": "1.0",
        }
    )

    assert prepare_calls == [(tmp_path / "mast3r_repo", tmp_path / "mast3r.pth", "cpu")]
    assert len(match_calls) == 2
    assert [payload["request"] for payload in result["payloads"]] == [
        first_request,
        second_request,
    ]
    assert len(result["payloads"][0]["matches"]) == 1
    assert result["payloads"][1]["matches"] == []


def test_worker_cleans_batch_runtime_when_later_request_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = [
        _request(tmp_path, frame_id="1", mask_value=True),
        _request(tmp_path, frame_id="2", mask_value=True),
    ]
    matcher = object()
    prepare_calls: list[object] = []
    match_calls: list[object] = []
    cleanup_calls: list[str] = []

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def empty_cache() -> None:
            cleanup_calls.append("cuda")

    class FakeTorch:
        cuda = FakeCuda()

    def fake_prepare(repo: Path, checkpoint: Path, device: str) -> object:
        prepare_calls.append((repo, checkpoint, device))
        return matcher

    def fake_matches(
        observation_image: np.ndarray,
        rendering_image: np.ndarray,
        prepared_matcher: object,
        **options: Any,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], np.ndarray]:
        del observation_image, rendering_image, options
        match_calls.append(prepared_matcher)
        if len(match_calls) == 2:
            raise RuntimeError("second request failed")
        points = np.asarray([[0.0, 0.0]], dtype=np.float64)
        return points, points.copy(), (1, 1), np.asarray([1.0])

    monkeypatch.setattr(
        mast3r_worker_module,
        "_load_mast3r_runtime",
        lambda: (FakeTorch, fake_prepare, fake_matches),
    )
    monkeypatch.setattr(
        mast3r_worker_module.gc,
        "collect",
        lambda: cleanup_calls.append("gc"),
    )
    with pytest.raises(RuntimeError, match="second request failed"):
        mast3r_worker_module.run(
            {
                "requests": requests,
                "artifact_root": str(tmp_path),
                "mast3r_repo": str(tmp_path / "mast3r_repo"),
                "checkpoint_path": str(tmp_path / "mast3r.pth"),
                "device": "cpu",
                "backend": {"name": "mast3r"},
                "payload_schema_version": "1.0",
            }
        )

    assert len(prepare_calls) == 1
    assert match_calls == [matcher, matcher]
    assert cleanup_calls == ["gc", "cuda"]
