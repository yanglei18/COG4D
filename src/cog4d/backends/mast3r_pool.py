"""A bounded, ordered pool of private MASt3R inference processes."""

from __future__ import annotations

import json
import socket
import subprocess
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cog4d.backends.source_runtime import SourceRuntime

_INITIALIZING = threading.BoundedSemaphore(3)


def _service() -> Path:
    # The G49 launcher copies these three files to the same private directory.
    local = Path(__file__).with_name("mast3r_service_worker.py")
    if local.is_file():
        return local
    return Path(__file__).parents[1] / "workers/mast3r_service_worker.py"


class _Process:
    def __init__(self, runtime: SourceRuntime) -> None:
        self.runtime = runtime
        self.process: subprocess.Popen[bytes] | None = None
        self.channel: socket.socket | None = None

    def start(self) -> socket.socket:
        if self.channel is not None:
            return self.channel
        parent, child = socket.socketpair()
        try:
            parent.settimeout(self.runtime.timeout_seconds)
            self.process = subprocess.Popen(
                [
                    str(self.runtime.python_executable),
                    "-B",
                    str(_service()),
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
                cwd=self.runtime.source_root,
                env=self.runtime.worker_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.channel = parent
        return parent

    def run(self, job: dict[str, Any]) -> list[object]:
        from cog4d.backends.source_runtime import worker_job_payload

        # Limit simultaneous checkpoint deserializations, not warm inference.
        gate = _INITIALIZING if self.channel is None else nullcontext()
        with gate, self.runtime.stage_workspace("matching_resident") as directory:
            payload = worker_job_payload(
                runtime=self.runtime, job=job, workspace=directory
            )
            channel = self.start()
            try:
                channel.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")
                with channel.makefile("rb") as response:
                    line = response.readline()
            except OSError as exc:
                raise RuntimeError(
                    f"MASt3R worker communication failed: {exc}"
                ) from exc
            if not line:
                raise RuntimeError("MASt3R worker exited without a response")
            result = json.loads(line)
            if self.runtime.keep_worker_artifacts:
                (directory / "job.json").write_text(json.dumps(payload))
                (directory / "result.json").write_bytes(line)
            if result.get("status") != "success":
                raise RuntimeError(f"MASt3R worker failed: {result.get('error')}")
            rows = result.get("payloads")
            if not isinstance(rows, list) or len(rows) != len(job["requests"]):
                raise RuntimeError("MASt3R worker returned an invalid result count")
            return rows

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        child, self.process = self.process, None
        if child is not None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


class MatcherPool:
    """One model per selected device. A free device takes the next chunk."""

    def __init__(
        self, runtimes: Sequence[SourceRuntime], *, batch_size: int, chunk_size: int
    ) -> None:
        if not 1 <= len(runtimes) <= 8:
            raise ValueError("Expected one to eight MASt3R workers")
        if type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise ValueError("Invalid MASt3R inference batch size")
        if type(chunk_size) is not int or not 1 <= chunk_size <= 256:
            raise ValueError("Invalid MASt3R request chunk size")
        self.workers = [_Process(runtime) for runtime in runtimes]
        self.batch_size = batch_size
        self.chunk_size = max(batch_size, chunk_size)
        self.lock = threading.Lock()
        self.counts = [0] * len(runtimes)

    def match(
        self, requests: list[dict[str, Any]], shared_job: Mapping[str, Any]
    ) -> list[object]:
        if not requests:
            return []
        with self.lock:
            try:
                return self._dispatch(requests, shared_job)
            except BaseException:
                self.close()
                raise

    def _dispatch(
        self, requests: list[dict[str, Any]], shared_job: Mapping[str, Any]
    ) -> list[object]:
        # Reuse only exact duplicates within one validated call. No cache
        # crosses model, scene, mask, reference, configuration or trial boundaries.
        positions: dict[bytes, int] = {}
        unique: list[dict[str, Any]] = []
        order = []
        for item in requests:
            key = json.dumps(item, sort_keys=True, allow_nan=False).encode()
            index = positions.setdefault(key, len(unique))
            if index == len(unique):
                unique.append(item)
            order.append(index)
        size = self.chunk_size
        result: list[object] = [None] * len(unique)
        pending = iter(range(0, len(unique), size))
        cancelled = threading.Event()
        take = threading.Lock()

        def serve(i: int) -> None:
            while not cancelled.is_set():
                with take:
                    offset = next(pending, None)
                if offset is None:
                    break
                chunk = unique[offset : offset + size]
                try:
                    rows = self.workers[i].run(
                        {
                            **shared_job,
                            "requests": chunk,
                            "inference_batch_size": self.batch_size,
                        }
                    )
                    for row, original in zip(rows, chunk, strict=True):
                        if not isinstance(row, dict) or row.get("request") != original:
                            raise RuntimeError("MASt3R worker changed request order")
                        if row.get("backend") != shared_job["backend"]:
                            raise RuntimeError("MASt3R worker changed provenance")
                    result[offset : offset + len(chunk)] = rows
                    self.counts[i] += len(chunk)
                except BaseException:
                    cancelled.set()
                    raise

        workers = min(len(self.workers), (len(unique) + size - 1) // size)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(serve, range(workers)))
        if any(row is None for row in result):
            raise RuntimeError("Missing MASt3R worker output")
        return [result[i] for i in order]

    def close(self) -> None:
        for worker in self.workers:
            worker.close()
