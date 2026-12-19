"""Real MASt3R dense-matching backend behind an isolated worker process."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from cog4d.backends.registry import register_backend
from cog4d.backends.source_provenance import inspect_git_source
from cog4d.backends.source_runtime import SourceRuntime, run_worker
from cog4d.contracts.correspondence import (
    PAIR_MATCH_PAYLOAD_SCHEMA_VERSION,
    PairMatchPayload,
    PairMatchRequest,
)
from cog4d.contracts.geometry import ArrayArtifact, BackendProvenance, FileArtifact
from cog4d.contracts.provenance import SourceCheckoutProvenance
from cog4d.io.artifacts import sha256_file

if TYPE_CHECKING:
    from cog4d.backends.mast3r_pool import MatcherPool


def _options(cfg: Mapping[str, object]) -> Mapping[str, object]:
    value = cfg.get("options", {})
    if not isinstance(value, Mapping):
        raise TypeError("MASt3R backend options must be a mapping")
    return value


def _int_option(
    options: Mapping[str, object],
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"MASt3R option {name} must be an integer")
    if value < minimum:
        raise ValueError(f"MASt3R option {name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"MASt3R option {name} must be at most {maximum}")
    return value


def _float_option(
    options: Mapping[str, object],
    name: str,
    default: float,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"MASt3R option {name} must be numeric")
    result = float(value)
    if result < minimum or (maximum is not None and result > maximum):
        interval = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"MASt3R option {name} must be in {interval}")
    return result


def _required_string_option(options: Mapping[str, object], name: str) -> str:
    value = options.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"MASt3R option {name} must be a non-empty string")
    return value.strip()


@register_backend("matching", "mast3r")
class Mast3RDenseMatcherBackend:
    """Match observation/render pairs in their declared processed grids."""

    def __init__(self, cfg: Mapping[str, object]) -> None:
        self._runtime = SourceRuntime.from_config(
            cfg,
            backend_name="mast3r",
            required_entrypoints=(),
            required_option_paths=("mast3r_repo",),
        )
        self._options = _options(cfg)
        if self._runtime.dtype.lower() not in {"float32", "fp32"}:
            raise ValueError(
                "the audited MASt3R wrapper supports only float32/fp32 inference"
            )
        self._mast3r_repo = Path(str(self._options["mast3r_repo"])).resolve()
        self._mast3r_source_commit = _required_string_option(
            self._options,
            "mast3r_source_commit",
        )
        self._artifact_root = Path(str(self._options["artifact_root"])).resolve()
        if self._mast3r_repo == self._runtime.source_root:
            if self._runtime.source_commit != self._mast3r_source_commit:
                raise RuntimeError("MASt3R declared source commit mismatch")
            self._mast3r_source_state = None
        else:
            self._mast3r_source_state = inspect_git_source(
                self._mast3r_repo,
                declared_commit=self._mast3r_source_commit,
                allow_dirty_source=self._runtime.allow_dirty_source,
            )
        if not self._runtime.checkpoint_path.is_file():
            raise FileNotFoundError(
                "MASt3R checkpoint must be a regular file: "
                f"{self._runtime.checkpoint_path}"
            )
        self._validate_mast3r_checkout()
        if not self._artifact_root.is_dir():
            raise FileNotFoundError(
                f"MASt3R artifact_root is not a directory: {self._artifact_root}"
            )
        self._max_side = _int_option(self._options, "max_side", 512, minimum=16)
        self._nn_subsample = _int_option(self._options, "nn_subsample", 4, minimum=1)
        self._nn_block_size = _int_option(self._options, "nn_block_size", 0, minimum=0)
        self._confidence_min_weight = _float_option(
            self._options,
            "confidence_min_weight",
            0.2,
            minimum=0.0,
            maximum=1.0,
        )
        self._confidence_power = _float_option(
            self._options, "confidence_power", 1.5, minimum=0.0
        )
        preload = self._options.get("preload_model", False)
        if not isinstance(preload, bool):
            raise TypeError("MASt3R option preload_model must be a boolean")
        self._preload_model = preload
        self._inference_batch_size = _int_option(
            self._options, "inference_batch_size", 1, minimum=1, maximum=32
        )
        self._request_chunk_size = _int_option(
            self._options, "request_chunk_size", 12, minimum=1, maximum=256
        )
        self._worker_runtimes = self._parallel_worker_runtimes()
        self._pool: MatcherPool | None = None

    def match(self, request: PairMatchRequest) -> PairMatchPayload:
        """Run one request through the shared batch boundary."""

        return self.match_many((request,))[0]

    def match_many(
        self,
        requests: Sequence[PairMatchRequest],
    ) -> tuple[PairMatchPayload, ...]:
        """Match an ordered batch and validate each returned request and provenance."""

        request_batch = tuple(requests)
        for index, request in enumerate(request_batch):
            if not isinstance(request, PairMatchRequest):
                raise TypeError(
                    "MASt3R request batch contains a non-PairMatchRequest "
                    f"at index {index}"
                )
            self._validate_request_artifacts(request)
        if not request_batch:
            return ()

        job: dict[str, Any] = {
            "artifact_root": str(self._artifact_root),
            "mast3r_repo": str(self._mast3r_repo),
            "max_side": self._max_side,
            "nn_subsample": self._nn_subsample,
            "nn_block_size": self._nn_block_size,
            "confidence_min_weight": self._confidence_min_weight,
            "confidence_power": self._confidence_power,
            "payload_schema_version": PAIR_MATCH_PAYLOAD_SCHEMA_VERSION,
            "backend": self._provenance().to_dict(),
        }
        payload_rows = self._match_request_shards(request_batch, job)
        provenance = self._provenance()
        payloads: list[PairMatchPayload] = []
        for index, (payload_raw, request) in enumerate(
            zip(payload_rows, request_batch, strict=True)
        ):
            if not isinstance(payload_raw, Mapping):
                raise RuntimeError(
                    f"MASt3R worker payload at index {index} is not an object"
                )
            payload = PairMatchPayload.from_dict(payload_raw)
            if payload.request != request:
                raise RuntimeError(
                    "MASt3R worker changed or reordered the authoritative "
                    f"request at index {index}"
                )
            if payload.backend != provenance:
                raise RuntimeError(
                    f"MASt3R worker changed backend provenance at index {index}"
                )
            payloads.append(payload)
        return tuple(payloads)

    def _parallel_worker_runtimes(self) -> tuple[SourceRuntime, ...]:
        """Resolve optional physical-GPU workers without changing model semantics."""

        raw_devices = self._options.get("parallel_cuda_visible_devices")
        if raw_devices is None:
            return (self._runtime,)
        if not isinstance(raw_devices, (list, tuple)):
            raise TypeError(
                "MASt3R option parallel_cuda_visible_devices must be a sequence"
            )
        devices = tuple(str(item).strip() for item in raw_devices)
        if not devices or any(not item for item in devices):
            raise ValueError(
                "MASt3R parallel_cuda_visible_devices must contain non-empty values"
            )
        if len(devices) != len(set(devices)):
            raise ValueError(
                "MASt3R parallel_cuda_visible_devices must contain unique values"
            )
        if len(devices) > 8:
            raise ValueError(
                "MASt3R parallel_cuda_visible_devices supports at most 8 workers"
            )
        return tuple(
            replace(
                self._runtime,
                environment=MappingProxyType(
                    {
                        **dict(self._runtime.environment),
                        "CUDA_VISIBLE_DEVICES": visible_device,
                    }
                ),
            )
            for visible_device in devices
        )

    def _match_request_shards(
        self,
        requests: tuple[PairMatchRequest, ...],
        shared_job: Mapping[str, Any],
    ) -> list[object]:
        """Run deterministic request shards and restore authoritative order."""

        if self._preload_model:
            if self._pool is None:
                from cog4d.backends.mast3r_pool import MatcherPool

                self._pool = MatcherPool(
                    self._worker_runtimes,
                    batch_size=self._inference_batch_size,
                    chunk_size=self._request_chunk_size,
                )
            return self._pool.match(
                [request.to_dict() for request in requests], dict(shared_job)
            )

        if self._inference_batch_size > 1:
            shared_job = {
                **shared_job,
                "inference_batch_size": self._inference_batch_size,
            }
        worker_count = min(len(self._worker_runtimes), len(requests))
        if worker_count == 1:
            return self._run_request_shard(
                runtime=self._worker_runtimes[0],
                worker_index=0,
                indexed_requests=tuple(enumerate(requests)),
                shared_job=shared_job,
            )[1]

        shards: list[list[tuple[int, PairMatchRequest]]] = [
            [] for _ in range(worker_count)
        ]
        for index, request in enumerate(requests):
            shards[index % worker_count].append((index, request))
        ordered: list[object | None] = [None] * len(requests)
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="cog4d-mast3r",
        ) as executor:
            futures = [
                executor.submit(
                    self._run_request_shard,
                    runtime=self._worker_runtimes[worker_index],
                    worker_index=worker_index,
                    indexed_requests=tuple(shard),
                    shared_job=shared_job,
                )
                for worker_index, shard in enumerate(shards)
            ]
            for future in futures:
                indices, payloads = future.result()
                for index, payload in zip(indices, payloads, strict=True):
                    ordered[index] = payload
        if any(payload is None for payload in ordered):
            raise RuntimeError("MASt3R parallel workers left an unfilled request slot")
        return [payload for payload in ordered if payload is not None]

    @staticmethod
    def _run_request_shard(
        *,
        runtime: SourceRuntime,
        worker_index: int,
        indexed_requests: tuple[tuple[int, PairMatchRequest], ...],
        shared_job: Mapping[str, Any],
    ) -> tuple[tuple[int, ...], list[object]]:
        indices = tuple(index for index, _ in indexed_requests)
        job = {
            **dict(shared_job),
            "requests": [request.to_dict() for _, request in indexed_requests],
        }
        with runtime.stage_workspace(f"matching_{worker_index:02d}") as workspace:
            result = run_worker(
                runtime=runtime,
                worker_name="mast3r_worker",
                job=job,
                workspace=workspace,
            )
        payload_rows = result.get("payloads")
        if not isinstance(payload_rows, list):
            raise RuntimeError("MASt3R worker did not return a payloads list")
        if len(payload_rows) != len(indexed_requests):
            raise RuntimeError(
                "MASt3R worker returned a different number of payloads: "
                f"{len(payload_rows)} != {len(indexed_requests)}"
            )
        return indices, payload_rows

    def close(self) -> None:
        """Release any resident workers started by this backend."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def _validate_mast3r_checkout(self) -> None:
        if (
            self._mast3r_repo.name == "mast3r"
            and (self._mast3r_repo / "model.py").is_file()
        ):
            package_root = self._mast3r_repo
            repository_root = self._mast3r_repo.parent
        elif (self._mast3r_repo / "mast3r" / "model.py").is_file():
            package_root = self._mast3r_repo / "mast3r"
            repository_root = self._mast3r_repo
        else:
            raise FileNotFoundError(
                "MASt3R repository must contain model.py either directly or under "
                f"mast3r/: {self._mast3r_repo}"
            )
        dust3r_checkout = repository_root / "dust3r"
        dust3r_package = (
            dust3r_checkout / "dust3r"
            if (dust3r_checkout / "dust3r" / "inference.py").is_file()
            else dust3r_checkout
        )
        required = (
            package_root / "fast_nn.py",
            dust3r_package / "inference.py",
            dust3r_package / "datasets" / "utils" / "transforms.py",
        )
        missing = [path for path in required if not path.is_file()]
        if missing:
            rendered = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(
                f"MASt3R repository lacks required runtime modules: {rendered}"
            )

    def _validate_request_artifacts(self, request: PairMatchRequest) -> None:
        self._validate_artifact(request.observation_image)
        self._validate_artifact(request.rendering_image)
        if request.observation_mask is not None:
            self._validate_artifact(request.observation_mask)
        if request.rendering_validity is not None:
            self._validate_artifact(request.rendering_validity)

    def _validate_artifact(self, artifact: FileArtifact | ArrayArtifact) -> None:
        relative = Path(artifact.path)
        if relative.is_absolute():
            raise RuntimeError(
                "MASt3R request artifacts must be artifact-root relative"
            )
        path = (self._artifact_root / relative).resolve()
        if self._artifact_root not in path.parents or not path.is_file():
            raise FileNotFoundError(
                f"MASt3R request artifact is missing or escapes artifact_root: {path}"
            )
        if sha256_file(path) != artifact.sha256:
            raise RuntimeError(f"MASt3R request artifact hash mismatch: {path}")
        if isinstance(artifact, FileArtifact) and artifact.byte_count is not None:
            if path.stat().st_size != artifact.byte_count:
                raise RuntimeError(f"MASt3R request artifact size mismatch: {path}")

    def _provenance(self) -> BackendProvenance:
        runtime = self._runtime
        mast3r_source = self._mast3r_source_state
        return BackendProvenance(
            name=runtime.backend_name,
            source_commit=runtime.source_commit,
            source_dirty=runtime.source_dirty,
            source_fingerprint_sha256=runtime.source_fingerprint_sha256,
            source_fingerprint_algorithm=runtime.source_fingerprint_algorithm,
            checkpoint_id=(
                runtime.checkpoint_sha256
                or runtime.source_commit
                or runtime.backend_name
            ),
            checkpoint_sha256=runtime.checkpoint_sha256,
            config_hash=runtime.config_hash,
            device=runtime.device,
            dtype=runtime.dtype,
            auxiliary_sources=()
            if mast3r_source is None
            else (
                SourceCheckoutProvenance(
                    name="mast3r",
                    commit=mast3r_source.commit,
                    dirty=mast3r_source.dirty,
                    fingerprint_sha256=mast3r_source.fingerprint_sha256,
                    fingerprint_algorithm=mast3r_source.fingerprint_algorithm,
                ),
            ),
        )
