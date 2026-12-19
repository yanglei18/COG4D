"""CPU regressions for sequential jobs and micro-batches."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_mast3r_worker import _request

from cog4d.workers import mast3r_worker as worker


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    xy = np.array([[0, 0], [7, 5]])
    result = (xy, xy, (8, 6), np.ones(2))
    prepare = Mock(side_effect=lambda *_: object())
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    single = Mock(return_value=result)
    batch = Mock(side_effect=lambda pairs, *args, **kwargs: [result] * len(pairs))
    monkeypatch.setattr(
        worker, "_load_mast3r_runtime", lambda: (torch, prepare, single)
    )
    monkeypatch.setattr(
        worker, "_adapter", lambda: SimpleNamespace(_run_mast3r_batch=batch)
    )
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"first")
    job = {
        "artifact_root": str(tmp_path),
        "checkpoint_path": str(checkpoint),
        "mast3r_repo": str(tmp_path / "repo"),
        "device": "cpu",
        "backend": {"name": "mast3r"},
        "payload_schema_version": "1.0",
        "requests": [
            _request(tmp_path, frame_id=str(i), mask_value=i != 1) for i in range(3)
        ],
    }
    return job, prepare, batch


def test_resident_reloads_incompatible_models(runtime):
    job, prepare, _ = runtime
    resident = worker.ResidentMatcher()
    resident.run(job)
    resident.run(dict(job, nn_subsample=8))
    assert prepare.call_count == 1
    Path(job["checkpoint_path"]).write_bytes(b"second")
    resident.run(job)
    assert prepare.call_count == 2
    for index, (key, value) in enumerate(
        [
            ("device", "cuda:1"),
            ("mast3r_repo", "other"),
            ("backend", {"checkpoint_sha256": "other"}),
            ("checkpoint_path", "new.pth"),
        ],
        start=3,
    ):
        job[key] = value
        resident.run(job)
        assert prepare.call_count == index
    resident.close()


def test_batches_match_serial_and_cache_only_rgb(runtime, monkeypatch):
    job, _, batch = runtime
    expected = worker.run(job)
    load = Mock(wraps=worker._load_rgb)
    monkeypatch.setattr(worker, "_load_rgb", load)
    actual = worker.run(dict(job, inference_batch_size=2))
    assert actual == expected
    assert [item["support_match_count"] for item in actual["items"]] == [1, 0, 1]
    assert load.call_count == 2
    assert [len(call.args[0]) for call in batch.call_args_list] == [2, 1]
    assert all(call.kwargs["batch_size"] == 2 for call in batch.call_args_list)


def test_shared_image_with_bad_hash_is_rejected(runtime):
    job, _, batch = runtime
    job["requests"][1]["observation_image"]["sha256"] = "wrong"
    with pytest.raises(RuntimeError, match="hash mismatch"):
        worker.run(dict(job, inference_batch_size=2))
    batch.assert_not_called()


def test_serial_decode_reuse_still_checks_each_candidate(runtime, monkeypatch):
    job, _, _ = runtime
    root = Path(job["artifact_root"])
    item = job["requests"][1]["observation_image"]
    copy = root / "same-content.png"
    copy.write_bytes((root / item["path"]).read_bytes())
    item["path"] = copy.name
    load = Mock(wraps=worker._load_rgb)
    monkeypatch.setattr(worker, "_load_rgb", load)
    worker.run(job)
    assert load.call_count == 2
    copy.write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        worker.run(job)
