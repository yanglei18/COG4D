"""Exercise the real worker sockets and process lifetime without a GPU."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cog4d.backends import mast3r_pool
from cog4d.backends.source_runtime import SourceRuntime

_SERVICE = r"""
import json
import os
import socket
import sys
import time
from pathlib import Path

sock = socket.socket(fileno=int(sys.argv[1]))
with sock as channel, channel.makefile("rb") as stream:
    for call, line in enumerate(stream, 1):
        job = json.loads(line)
        mode = job["mode"]
        requests = job["requests"]
        if mode == "schedule":
            # Chunk 0 cannot finish until another process takes chunk 2.
            marker = Path("third-started")
            if requests[0]["index"] == 0:
                while not marker.exists():
                    time.sleep(0.005)
            if requests[0]["index"] == 4:
                marker.touch()
        if mode == "timeout":
            channel.recv(1)  # Parent closes the channel on timeout.
            break
        if mode == "exit":
            break
        if mode == "bad-json":
            channel.sendall(b"invalid\n")
            continue
        rows = [
            dict(request=item, backend=job["backend"], pid=os.getpid(), call=call,
                 size=len(requests), batch=job["inference_batch_size"])
            for item in requests
        ]
        response = dict(status="success", payloads=rows)
        if mode == "error":
            response = dict(status="failed", error="fixture failure")
        if mode == "count":
            rows.pop()
        if mode == "order":
            rows.reverse()
        if mode == "provenance":
            rows[0]["backend"] = {}
        channel.sendall(json.dumps(response).encode() + b"\n")
"""


@pytest.fixture
def pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[mast3r_pool.MatcherPool]:
    service = tmp_path / "service.py"
    service.write_text(_SERVICE, encoding="utf-8")
    monkeypatch.setattr(mast3r_pool, "_service", lambda: service)
    runtime = SourceRuntime(
        backend_name="mast3r",
        source_root=tmp_path,
        python_executable=Path(sys.executable),
        checkpoint_path=tmp_path / "unused",
        source_commit=None,
        source_dirty=False,
        source_fingerprint_sha256=None,
        source_fingerprint_algorithm=None,
        allow_dirty_source=False,
        checkpoint_sha256=None,
        config_hash=None,
        device="cpu",
        dtype="float32",
        python_paths=(),
        environment={},
        work_root=tmp_path,
        timeout_seconds=5,
        keep_worker_artifacts=False,
    )
    instance = mast3r_pool.MatcherPool([runtime, runtime], batch_size=2, chunk_size=2)
    try:
        yield instance
    finally:
        instance.close()


def _job(mode: str = "ok") -> dict[str, Any]:
    return {"backend": {"name": "mast3r"}, "mode": mode}


def test_only_exact_duplicates_share_inference_within_one_call(
    pool: mast3r_pool.MatcherPool,
) -> None:
    assert pool.match([], _job()) == []
    assert all(worker.process is None for worker in pool.workers)
    first = {"index": 0, "mask": {"path": "a"}}
    second = {"index": 0, "mask": {"path": "b"}}
    requests = [first, second, dict(reversed(list(first.items())))]
    rows: list[Any] = pool.match(requests, _job())
    assert [row["request"] for row in rows] == requests
    assert all(row["size"] == row["batch"] == 2 for row in rows)
    assert pool.counts == [2, 0]
    child = pool.workers[0].process
    assert child is not None and child.poll() is None
    repeated: list[Any] = pool.match([first], _job())
    assert repeated[0]["pid"] == rows[0]["pid"] == child.pid
    assert repeated[0]["call"] == 2
    assert pool.counts == [3, 0]
    pool.close()
    assert child.poll() == 0


def test_available_worker_takes_next_chunk_while_first_is_blocked(
    pool: mast3r_pool.MatcherPool,
) -> None:
    requests = [{"index": i} for i in range(5)]
    rows: list[Any] = pool.match(requests, _job("schedule"))
    assert [row["request"] for row in rows] == requests
    assert rows[0]["pid"] != rows[2]["pid"] == rows[4]["pid"]
    assert [row["size"] for row in rows] == [2, 2, 2, 2, 1]
    assert sorted(pool.counts) == [2, 3]


@pytest.mark.parametrize(
    "mode,message",
    [
        ("timeout", "communication failed"),
        ("exit", "without a response"),
        ("error", "fixture failure"),
        ("count", "invalid result count"),
        ("order", "changed request order"),
        ("provenance", "changed provenance"),
        ("bad-json", "Expecting value"),
    ],
)
def test_failure_reaps_both_active_and_idle_processes(
    pool: mast3r_pool.MatcherPool, mode: str, message: str, tmp_path: Path
) -> None:
    requests = [{"index": i} for i in range(5)]
    pool.match(requests, _job("schedule"))
    children = [worker.process for worker in pool.workers]
    if mode == "timeout":
        channel = pool.workers[0].channel
        assert channel is not None
        channel.settimeout(0.1)
    with pytest.raises((RuntimeError, json.JSONDecodeError), match=message):
        pool.match(requests[:2], _job(mode))
    assert all(child is not None and child.poll() is not None for child in children)
    assert all(
        worker.channel is None and worker.process is None for worker in pool.workers
    )
    assert not list(tmp_path.glob("cog4d_mast3r_matching_resident_*"))
    assert len(pool.match(requests[:1], _job())) == 1
