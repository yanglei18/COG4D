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
import time
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

BACKEND_SHA256 = "3455b7ab5bcd0488de4dcb72d5a58b65d01679420f5443b90a8953a4eca8c5fd"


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
        lock = Path(f"/tmp/cog4d-multi-object-gpu{gpu}.lock").open("rb")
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
    from mast3r_pool import MatcherPool  # type: ignore[import-not-found]

    sys.argv = sys.argv[1:]
    entry = Path(sys.argv[0]).resolve(strict=True)
    sys.path[0] = str(entry.parent)
    from cog4d.backends.mast3r import Mast3RDenseMatcherBackend
    from cog4d.contracts import serialization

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
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        decoder.get_type_hints = resolve
        backend._match_request_shards = original
        backend.close = original_close
        for _, resources, _ in pools.values():
            resources.close()


if __name__ == "__main__":
    main()
