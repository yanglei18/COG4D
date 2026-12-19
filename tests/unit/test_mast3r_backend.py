"""CPU-only tests for the isolated MASt3R backend boundary."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from cog4d.backends import mast3r as mast3r_module
from cog4d.backends.mast3r import Mast3RDenseMatcherBackend
from cog4d.contracts.correspondence import PairMatchRequest
from cog4d.contracts.geometry import ArrayArtifact, BackendProvenance, FileArtifact
from cog4d.contracts.grounding import SimilarityTransform
from cog4d.contracts.pixels import (
    CropPolicy,
    PaddingPolicy,
    PixelCenterConvention,
    PixelGridMetadata,
    PixelIndexConvention,
    ResizeCoordinateConvention,
    ResizePolicy,
)
from cog4d.workers.mast3r_worker import (
    _grid_coordinate,
    _inverse_align_corners,
    _normalized_confidences,
)

_CONFIG_SHA = "1" * 64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _commit_checkout(checkout: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(checkout), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "-c",
            "user.name=COG4D Tests",
            "-c",
            "user.email=cog4d-tests@example.invalid",
            "commit",
            "-q",
            "-m",
            message,
        ],
        check=True,
    )


def _head(checkout: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _grid(width: int, height: int) -> PixelGridMetadata:
    return PixelGridMetadata(
        source_resolution=(width, height),
        resized_resolution=(width, height),
        processed_resolution=(width, height),
        source_to_processed=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        resize_policy=ResizePolicy.NONE,
        resize_coordinate_convention=ResizeCoordinateConvention.ASYMMETRIC,
        crop_policy=CropPolicy.NONE,
        padding_policy=PaddingPolicy.NONE,
        pixel_center_convention=PixelCenterConvention.INTEGER,
        pixel_index_convention=PixelIndexConvention.ZERO_BASED_XY,
    )


def _request(root: Path) -> PairMatchRequest:
    observation = root / "observation.png"
    rendering = root / "rendering.png"
    observation_mask = root / "observation_mask.npy"
    rendering_validity = root / "rendering_validity.npy"
    Image.new("RGB", (8, 6), color=(20, 40, 60)).save(observation)
    Image.new("RGB", (10, 4), color=(80, 100, 120)).save(rendering)
    np.save(observation_mask, np.ones((6, 8), dtype=np.bool_))
    np.save(rendering_validity, np.ones((4, 10), dtype=np.bool_))
    return PairMatchRequest(
        sequence_id="sequence_a",
        track_uid="track_a",
        frame_id="000001",
        frame_index=1,
        candidate_index=2,
        observation_image=FileArtifact(
            path=observation.name,
            sha256=_sha256(observation),
            media_type="image/png",
            byte_count=observation.stat().st_size,
        ),
        rendering_image=FileArtifact(
            path=rendering.name,
            sha256=_sha256(rendering),
            media_type="image/png",
            byte_count=rendering.stat().st_size,
        ),
        observation_grid=_grid(8, 6),
        rendering_grid=_grid(10, 4),
        render_initialization=SimilarityTransform(),
        render_initialization_source="legacy_extent_center_v1",
        observation_mask=ArrayArtifact(
            path=observation_mask.name,
            sha256=_sha256(observation_mask),
            shape=(6, 8),
            dtype=np.dtype(np.bool_).str,
        ),
        rendering_validity=ArrayArtifact(
            path=rendering_validity.name,
            sha256=_sha256(rendering_validity),
            shape=(4, 10),
            dtype=np.dtype(np.bool_).str,
        ),
    )


def _config(root: Path) -> dict[str, object]:
    source = root / "source"
    source.mkdir()
    (source / "README").write_text("Independent source fixture\n", encoding="utf-8")
    repository = root / "mast3r_repo"
    for relative in (
        "mast3r/model.py",
        "mast3r/fast_nn.py",
        "dust3r/inference.py",
        "dust3r/datasets/utils/transforms.py",
    ):
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# runtime module\n", encoding="utf-8")
    for checkout in (source, repository):
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        _commit_checkout(checkout, "test source")
    source_commit = _head(source)
    checkpoint = root / "mast3r.pth"
    checkpoint.write_bytes(b"checkpoint")
    return {
        "name": "mast3r",
        "kind": "matching",
        "source_root": str(source),
        "source_commit": source_commit,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": None,
        "config_hash": _CONFIG_SHA,
        "device": "cuda:0",
        "dtype": "float32",
        "options": {
            "python_executable": sys.executable,
            "mast3r_repo": str(repository),
            "mast3r_source_commit": _head(repository),
            "artifact_root": str(root),
        },
    }


def test_backend_translates_worker_payload_without_changing_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    backend = Mast3RDenseMatcherBackend(_config(tmp_path))

    def fake_worker(**kwargs: Any) -> Mapping[str, Any]:
        job = kwargs["job"]
        assert job["requests"] == [request.to_dict()]
        assert job["artifact_root"] == str(tmp_path.resolve())
        return {
            "payloads": [
                {
                    "request": job["requests"][0],
                    "matches": [
                        {
                            "observation_pixel": [1.0, 2.0],
                            "rendering_pixel": [3.0, 1.0],
                            "confidence": 0.75,
                        }
                    ],
                    "backend": job["backend"],
                    "schema_version": job["payload_schema_version"],
                }
            ]
        }

    monkeypatch.setattr(mast3r_module, "run_worker", fake_worker)
    payload = backend.match(request)
    assert payload.request is not request
    assert payload.request == request
    assert payload.matches[0].observation_pixel == (1.0, 2.0)
    assert payload.matches[0].rendering_pixel == (3.0, 1.0)
    assert payload.backend.name == "mast3r"
    assert len(payload.backend.auxiliary_sources) == 1
    assert payload.backend.auxiliary_sources[0].name == "mast3r"
    assert payload.backend.auxiliary_sources[0].dirty is False


def test_single_mast3r_checkout_records_one_verified_source(tmp_path: Path) -> None:
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    config.update(
        source_root=options["mast3r_repo"],
        source_commit=options["mast3r_source_commit"],
    )
    provenance = Mast3RDenseMatcherBackend(config)._provenance()
    assert provenance.source_commit == options["mast3r_source_commit"]
    assert not provenance.auxiliary_sources
    options["mast3r_source_commit"] = "0" * 40
    with pytest.raises(RuntimeError, match="declared source commit"):
        Mast3RDenseMatcherBackend(config)


def test_dirty_secondary_checkout_requires_opt_in_and_records_fingerprint(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    repository = Path(str(options["mast3r_repo"]))
    (repository / "local_runtime_patch.py").write_text(
        "VALUE = 'dirty'\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="source checkout is dirty"):
        Mast3RDenseMatcherBackend(config)

    options["allow_dirty_source"] = True
    provenance = Mast3RDenseMatcherBackend(config)._provenance()
    assert provenance.source_dirty is False
    assert len(provenance.auxiliary_sources) == 1
    secondary = provenance.auxiliary_sources[0]
    assert secondary.name == "mast3r"
    assert secondary.dirty is True
    assert secondary.fingerprint_sha256 is not None
    assert secondary.fingerprint_algorithm == "git-recursive-diff-untracked-sha256-v2"
    assert BackendProvenance.from_dict(provenance.to_dict()) == provenance


def test_secondary_checkout_requires_declared_commit(tmp_path: Path) -> None:
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    options.pop("mast3r_source_commit")

    with pytest.raises(ValueError, match="mast3r_source_commit"):
        Mast3RDenseMatcherBackend(config)


def test_secondary_checkout_rejects_declared_commit_mismatch(tmp_path: Path) -> None:
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    options["mast3r_source_commit"] = "0" * 40

    with pytest.raises(RuntimeError, match="declared source commit"):
        Mast3RDenseMatcherBackend(config)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_match_many_uses_one_worker_and_preserves_request_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
    first_request = _request(tmp_path)
    second_request = replace(
        first_request,
        frame_id="000002",
        frame_index=2,
        candidate_index=3,
    )
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    if batch_size > 1:
        options["inference_batch_size"] = batch_size
    backend = Mast3RDenseMatcherBackend(config)
    worker_calls: list[dict[str, Any]] = []

    def fake_worker(**kwargs: Any) -> Mapping[str, Any]:
        job = kwargs["job"]
        worker_calls.append(job)
        return {
            "payloads": [
                {
                    "request": request,
                    "matches": [
                        {
                            "observation_pixel": [float(index), 0.0],
                            "rendering_pixel": [float(index), 0.0],
                            "confidence": 0.5 + 0.1 * index,
                        }
                    ],
                    "backend": job["backend"],
                    "schema_version": job["payload_schema_version"],
                }
                for index, request in enumerate(job["requests"])
            ]
        }

    monkeypatch.setattr(mast3r_module, "run_worker", fake_worker)
    payloads = backend.match_many((first_request, second_request))

    assert len(worker_calls) == 1
    if batch_size == 1:
        assert "inference_batch_size" not in worker_calls[0]
    else:
        assert worker_calls[0]["inference_batch_size"] == batch_size
    assert worker_calls[0]["requests"] == [
        first_request.to_dict(),
        second_request.to_dict(),
    ]
    assert tuple(payload.request for payload in payloads) == (
        first_request,
        second_request,
    )
    assert tuple(payload.matches[0].observation_pixel[0] for payload in payloads) == (
        0.0,
        1.0,
    )


@pytest.mark.parametrize("batch,chunk", [(1, 12), (32, 256)])
def test_pool_is_lazy_reused_and_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch: int, chunk: int
) -> None:
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    options.update(preload_model=True, parallel_cuda_visible_devices=["4", "5"])
    if batch > 1:
        options.update(inference_batch_size=batch, request_chunk_size=chunk)
    factory = Mock()
    monkeypatch.setitem(
        sys.modules, "cog4d.backends.mast3r_pool", Mock(MatcherPool=factory)
    )

    def match(requests: list[Any], job: dict[str, Any]) -> list[object]:
        return [
            dict(
                request=request,
                backend=job["backend"],
                matches=[],
                schema_version=job["payload_schema_version"],
            )
            for request in requests
        ]

    pool = factory.return_value
    pool.match.side_effect = match
    backend = Mast3RDenseMatcherBackend(config)
    assert backend.match_many(()) == ()
    factory.assert_not_called()
    first = _request(tmp_path)
    requests = (first, replace(first, frame_id="000002", frame_index=2))
    assert tuple(p.request for p in backend.match_many(requests)) == requests
    assert backend.match(first).request == first
    factory.assert_called_once_with(
        backend._worker_runtimes, batch_size=batch, chunk_size=chunk
    )
    assert len(backend._worker_runtimes) == 2
    assert pool.match.call_count == 2
    backend.close()
    backend.close()
    pool.close.assert_called_once_with()


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("preload_model", 1, TypeError),
        ("inference_batch_size", True, TypeError),
        ("inference_batch_size", 0, ValueError),
        ("inference_batch_size", 33, ValueError),
        ("request_chunk_size", 1.5, TypeError),
        ("request_chunk_size", 0, ValueError),
        ("request_chunk_size", 257, ValueError),
    ],
)
def test_pool_options_are_validated(
    tmp_path: Path, key: str, value: object, error: type[Exception]
) -> None:
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    options[key] = value
    with pytest.raises(error, match=key):
        Mast3RDenseMatcherBackend(config)


def test_match_many_parallel_workers_overlap_and_restore_request_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_request = _request(tmp_path)
    requests = tuple(
        replace(
            first_request,
            frame_id=f"{index:06d}",
            frame_index=index,
            candidate_index=index,
        )
        for index in range(4)
    )
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    options["parallel_cuda_visible_devices"] = ["4", "5"]
    backend = Mast3RDenseMatcherBackend(config)
    barrier = threading.Barrier(2)
    visible_devices: list[str] = []

    def fake_worker(**kwargs: Any) -> Mapping[str, Any]:
        runtime = kwargs["runtime"]
        job = kwargs["job"]
        visible_devices.append(runtime.environment["CUDA_VISIBLE_DEVICES"])
        barrier.wait(timeout=2.0)
        time.sleep(0.01)
        return {
            "payloads": [
                {
                    "request": request,
                    "matches": [
                        {
                            "observation_pixel": [float(request["frame_index"]), 0.0],
                            "rendering_pixel": [0.0, 0.0],
                            "confidence": 1.0,
                        }
                    ],
                    "backend": job["backend"],
                    "schema_version": job["payload_schema_version"],
                }
                for request in job["requests"]
            ]
        }

    monkeypatch.setattr(mast3r_module, "run_worker", fake_worker)
    payloads = backend.match_many(requests)

    assert set(visible_devices) == {"4", "5"}
    assert tuple(payload.request for payload in payloads) == requests
    assert tuple(payload.matches[0].observation_pixel[0] for payload in payloads) == (
        0.0,
        1.0,
        2.0,
        3.0,
    )


@pytest.mark.parametrize(
    "devices, error_type, match",
    [
        ("4,5", TypeError, "must be a sequence"),
        ([], ValueError, "non-empty"),
        (["4", "4"], ValueError, "unique"),
    ],
)
def test_parallel_visible_devices_are_validated(
    tmp_path: Path,
    devices: object,
    error_type: type[Exception],
    match: str,
) -> None:
    config = _config(tmp_path)
    options = config["options"]
    assert isinstance(options, dict)
    options["parallel_cuda_visible_devices"] = devices
    with pytest.raises(error_type, match=match):
        Mast3RDenseMatcherBackend(config)


def test_match_many_rejects_reordered_worker_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_request = _request(tmp_path)
    second_request = replace(first_request, frame_id="000002", frame_index=2)
    backend = Mast3RDenseMatcherBackend(_config(tmp_path))

    def fake_worker(**kwargs: Any) -> Mapping[str, Any]:
        job = kwargs["job"]
        return {
            "payloads": [
                {
                    "request": request,
                    "matches": [],
                    "backend": job["backend"],
                    "schema_version": job["payload_schema_version"],
                }
                for request in reversed(job["requests"])
            ]
        }

    monkeypatch.setattr(mast3r_module, "run_worker", fake_worker)
    with pytest.raises(RuntimeError, match="request at index 0"):
        backend.match_many((first_request, second_request))


def test_match_many_rejects_worker_provenance_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    backend = Mast3RDenseMatcherBackend(_config(tmp_path))

    def fake_worker(**kwargs: Any) -> Mapping[str, Any]:
        job = kwargs["job"]
        changed_backend = {**job["backend"], "name": "tampered"}
        return {
            "payloads": [
                {
                    "request": job["requests"][0],
                    "matches": [],
                    "backend": changed_backend,
                    "schema_version": job["payload_schema_version"],
                }
            ]
        }

    monkeypatch.setattr(mast3r_module, "run_worker", fake_worker)
    with pytest.raises(RuntimeError, match="provenance at index 0"):
        backend.match_many((request,))


def test_match_many_empty_batch_does_not_start_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mast3RDenseMatcherBackend(_config(tmp_path))

    def unexpected_worker(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError(f"empty batch started worker: {kwargs}")

    monkeypatch.setattr(mast3r_module, "run_worker", unexpected_worker)
    assert backend.match_many(()) == ()


def test_backend_fails_fast_on_missing_mast3r_package(tmp_path: Path) -> None:
    config = _config(tmp_path)
    repository = Path(str(config["options"]["mast3r_repo"]))  # type: ignore[index]
    (repository / "mast3r" / "model.py").unlink()
    _commit_checkout(repository, "remove model")
    options = config["options"]
    assert isinstance(options, dict)
    options["mast3r_source_commit"] = _head(repository)
    with pytest.raises(FileNotFoundError, match="must contain model.py"):
        Mast3RDenseMatcherBackend(config)


def test_backend_accepts_nested_dust3r_checkout_layout(tmp_path: Path) -> None:
    config = _config(tmp_path)
    repository = Path(str(config["options"]["mast3r_repo"]))  # type: ignore[index]
    legacy = repository / "dust3r"
    nested = legacy / "dust3r"
    for relative in ("inference.py", "datasets/utils/transforms.py"):
        source = legacy / relative
        destination = nested / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)

    _commit_checkout(repository, "use nested dust3r layout")
    options = config["options"]
    assert isinstance(options, dict)
    options["mast3r_source_commit"] = _head(repository)

    Mast3RDenseMatcherBackend(config)


def test_matcher_canvas_coordinates_are_mapped_to_each_processed_grid() -> None:
    matcher_points = np.asarray([[0.0, 0.0], [31.0, 15.0], [15.5, 7.5]])
    observation = _inverse_align_corners(
        matcher_points,
        matcher_resolution=(32, 16),
        processed_resolution=(8, 6),
    )
    rendering = _inverse_align_corners(
        matcher_points,
        matcher_resolution=(32, 16),
        processed_resolution=(10, 4),
    )
    np.testing.assert_allclose(observation[[0, 1]], [[0.0, 0.0], [7.0, 5.0]])
    np.testing.assert_allclose(rendering[[0, 1]], [[0.0, 0.0], [9.0, 3.0]])
    assert not np.allclose(observation, rendering)


def test_grid_convention_and_confidence_translation_are_bounded() -> None:
    grid = _grid(8, 6).to_dict()
    grid["pixel_center_convention"] = "half_integer_centers"
    grid["pixel_index_convention"] = "zero_based_yx"
    assert _grid_coordinate(np.asarray([2.0, 4.0]), grid) == (4.5, 2.5)
    weights = _normalized_confidences(
        np.asarray([float("nan"), 1.0, 2.0, 20.0]),
        min_weight=0.2,
        power=1.5,
    )
    assert np.all(np.isfinite(weights))
    assert np.all((weights >= 0.2) & (weights <= 1.0))
