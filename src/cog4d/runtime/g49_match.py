"""Entry point staged next to the sealed G49 drivers, for a single match job."""

from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import os
import runpy
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

BACKEND_SHA256 = "3455b7ab5bcd0488de4dcb72d5a58b65d01679420f5443b90a8953a4eca8c5fd"


def _shared_writer(write: Any, filename: str, dtype: str) -> Any:
    from cog4d.io.artifacts import safe_artifact_path, sha256_file

    # Each render thread emits all candidates for one observation in sequence.
    # Keep only the last crop per thread, never a run-wide image cache.
    local = threading.local()

    def persist(root: Path, relative: str, value: Any) -> Any:
        if not relative.endswith("/" + filename) or value.dtype.str != dtype:
            return write(root, relative, value)
        path = safe_artifact_path(root, relative)
        if not path.parent.name.startswith("candidate_"):
            return write(root, relative, value)
        # NPY distinguishes C and Fortran order even for equal pixel values.
        key = (
            path.parent.parent,
            value.shape,
            value.flags.f_contiguous,
            value.tobytes(),
        )
        if getattr(local, "key", None) == key:
            source, artifact = local.previous
            try:
                if (
                    not source.is_symlink()
                    and not source.stat().st_mode & 0o222
                    and sha256_file(source) == artifact.sha256
                ):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.hardlink_to(source)
                    return replace(
                        artifact, path=path.relative_to(root.resolve()).as_posix()
                    )
            except OSError:
                # Existing targets, unavailable links or a removed source use
                # the frozen writer's normal atomic replacement.
                pass
        artifact = write(root, relative, value)
        local.key = None
        try:
            path.chmod(path.stat().st_mode & 0o444)
        except OSError:
            return artifact
        local.key = key
        local.previous = path, artifact
        return artifact

    return persist


@contextmanager
def _pair_io() -> Iterator[None]:
    if os.environ.get("COG4D_KEEP_INTERMEDIATES") == "1":
        yield
        return
    from cog4d.pipeline import correspondence_stage

    stage: Any = correspondence_stage
    png, array = stage.png_artifact, stage.array_artifact
    try:
        stage.png_artifact = _shared_writer(png, "observation.png", "|u1")
        stage.array_artifact = _shared_writer(array, "observation_mask.npy", "|b1")
        yield
    finally:
        stage.png_artifact, stage.array_artifact = png, array


def _devices(primary: str, candidates: str, stack: ExitStack) -> list[str]:
    # The calling shell already holds the primary lock. Later object-level
    # shards use only their own card, leaving assignment to the outer queue.
    ids = candidates.split(",")
    if (
        primary not in ids
        or len(ids) != len(set(ids))
        or any(len(g) != 1 or g not in "0123456789" for g in ids)
    ):
        raise ValueError("Invalid MASt3R GPU assignment")
    chosen = [primary]
    if len(ids) == 1:
        return chosen
    available = int(
        Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
    )
    limit = max(1, min(8, (available // 1024**2 - 24) // 4))
    for gpu in ids:
        if len(chosen) >= limit:
            break
        if gpu == primary:
            continue
        # Ownership passes to the caller's ExitStack only for usable cards.
        lock = Path(f"/tmp/cog4d-multi-object-gpu{gpu}.lock").open("rb")  # noqa: SIM115
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            memory, usage = map(
                int,
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        gpu,
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                .strip()
                .split(","),
            )
            if memory <= 300 and usage <= 5:
                chosen.append(gpu)
                stack.enter_context(lock)
        finally:
            if gpu not in chosen:
                lock.close()
    return chosen


def main() -> None:
    # Import the sidecar before switching to the original program's path.
    from g49_projection import (  # type: ignore[import-not-found]
        accelerated_projection,
        accelerated_rendering,
    )
    from mast3r_pool import MatcherPool  # type: ignore[import-not-found]

    sys.argv = sys.argv[1:]
    entry = Path(sys.argv[0]).resolve(strict=True)
    sys.path[0] = str(entry.parent)
    from cog4d.backends.mast3r import Mast3RDenseMatcherBackend
    from cog4d.contracts import serialization
    from cog4d.correspondence import rendering
    from cog4d.pipeline import correspondence_stage

    backend: Any = Mast3RDenseMatcherBackend
    source = Path(inspect.getfile(backend))
    if hashlib.sha256(source.read_bytes()).hexdigest() != BACKEND_SHA256:
        raise RuntimeError("G49-A MASt3R backend differs from the frozen version")
    primary = os.environ["COG4D_MAST3R_CUDA_VISIBLE_DEVICES"]
    batch = int(os.environ["COG4D_MATCH_BATCH"])
    pools: dict[Any, tuple[Any, ExitStack, list[str]]] = {}

    def match(instance: Any, requests: Any, shared_job: Any) -> list[object]:
        if instance not in pools:
            with ExitStack() as stack:
                ids = _devices(
                    primary, os.environ.get("COG4D_MATCH_GPUS", primary), stack
                )
                rt = instance._runtime
                workers = [
                    replace(
                        rt,
                        environment=MappingProxyType(
                            {**rt.environment, "CUDA_VISIBLE_DEVICES": gpu}
                        ),
                    )
                    for gpu in ids
                ]
                pool = MatcherPool(workers, batch_size=batch, chunk_size=6)
                stack.callback(pool.close)
                pools[instance] = pool, stack.pop_all(), ids
        pool, _, ids = pools[instance]
        start = time.perf_counter()
        rows: list[object] = pool.match([r.to_dict() for r in requests], shared_job)
        print(
            json.dumps(
                {
                    "stage": "resident_mast3r",
                    "gpus": ids,
                    "batch": batch,
                    "requests": len(rows),
                    "cumulative_counts": pool.counts,
                    "pool_seconds": time.perf_counter() - start,
                }
            ),
            flush=True,
        )
        return rows

    original_close = backend.close

    def close(instance: Any) -> None:
        if instance in pools:
            pools.pop(instance)[1].close()
        original_close(instance)

    # Restrict the override to transport. match_many still verifies every
    # artifact, request, schema and provenance with the frozen implementation.
    original = backend._match_request_shards
    # A track can contain hundreds of thousands of instances of PixelMatch.
    # The pinned decoder resolves identical type annotations for every point.
    decoder: Any = serialization
    resolve = decoder.get_type_hints
    decoder.get_type_hints = lru_cache(maxsize=128)(resolve)
    backend._match_request_shards = match
    backend.close = close
    try:
        with (
            _pair_io(),
            accelerated_projection(correspondence_stage),
            accelerated_rendering(rendering),
        ):
            runpy.run_path(str(entry), run_name="__main__")
    finally:
        decoder.get_type_hints = resolve
        backend._match_request_shards = original
        backend.close = original_close
        for _, resources, _ in pools.values():
            resources.close()


if __name__ == "__main__":
    main()
