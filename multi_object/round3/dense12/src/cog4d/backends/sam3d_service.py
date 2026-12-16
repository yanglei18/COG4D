"""Lifecycle client for an asynchronously preloaded SAM3D worker."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from types import MappingProxyType
from typing import Any, TextIO

from cog4d.backends.source_runtime import (
    SourceRuntime,
    worker_job_payload,
    worker_script,
)
from cog4d.io.artifacts import atomic_write_json


class Sam3DServiceClient:
    """Preload one model while upstream foundation stages are still running."""

    def __init__(
        self, runtime: SourceRuntime, *, reproducible_inference: bool = False
    ) -> None:
        self._runtime = runtime
        self._reproducible = reproducible_inference
        self._workspace_context: AbstractContextManager[Path] | None = None
        self._workspace: Path | None = None
        self._process: subprocess.Popen[str] | None = None
        self._log_handle: TextIO | None = None
        self._counter = 0

    def start(self) -> None:
        if self._process is not None:
            return
        context = self._runtime.stage_workspace("completion_service")
        workspace = context.__enter__()
        requests = workspace / "requests"
        results = workspace / "results"
        requests.mkdir()
        results.mkdir()
        bootstrap_path = workspace / "bootstrap.json"
        ready_path = workspace / "ready.json"
        stop_path = workspace / "stop"
        atomic_write_json(
            bootstrap_path,
            worker_job_payload(
                runtime=self._runtime,
                job={"reproducible_inference": self._reproducible},
                workspace=workspace,
            ),
        )
        log_handle = (workspace / "service.log").open("w", encoding="utf-8")
        command = [
            str(self._runtime.python_executable),
            str(worker_script("sam3d_service_worker")),
            "--bootstrap",
            str(bootstrap_path),
            "--ready",
            str(ready_path),
            "--requests",
            str(requests),
            "--results",
            str(results),
            "--stop",
            str(stop_path),
        ]
        try:
            process = subprocess.Popen(
                command,
                cwd=self._runtime.source_root,
                env=self._runtime.worker_environment(),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except BaseException:
            log_handle.close()
            context.__exit__(*sys.exc_info())
            raise
        self._workspace_context = context
        self._workspace = workspace
        self._process = process
        self._log_handle = log_handle

    def run(self, job: dict[str, Any]) -> Mapping[str, Any]:
        self.start()
        workspace = self._require_workspace()
        self._wait_ready()
        self._counter += 1
        request_id = f"{self._counter:06d}"
        request_path = workspace / "requests" / f"{request_id}.json"
        result_path = workspace / "results" / f"{request_id}.json"
        atomic_write_json(request_path, job)
        result = self._wait_result(result_path)
        if result.get("status") != "success":
            diagnostic = str(result.get("diagnostic_message") or "unknown failure")
            raise RuntimeError(f"sam3d preloaded worker failed: {diagnostic}")
        return MappingProxyType(result)

    def close(self) -> None:
        process = self._process
        workspace = self._workspace
        context = self._workspace_context
        log_handle = self._log_handle
        self._process = None
        self._workspace = None
        self._workspace_context = None
        self._log_handle = None
        try:
            if process is not None and process.poll() is None and workspace is not None:
                (workspace / "stop").touch()
                try:
                    process.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10.0)
        finally:
            if log_handle is not None:
                log_handle.close()
            if context is not None:
                context.__exit__(None, None, None)

    def _wait_ready(self) -> None:
        workspace = self._require_workspace()
        ready = self._wait_result(workspace / "ready.json")
        if ready.get("status") != "ready":
            diagnostic = str(ready.get("diagnostic_message") or "unknown failure")
            raise RuntimeError(f"SAM3D preload failed: {diagnostic}")

    def _wait_result(self, path: Path) -> dict[str, Any]:
        deadline = time.monotonic() + self._runtime.timeout_seconds
        while time.monotonic() < deadline:
            if path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise RuntimeError(
                        f"SAM3D service response is not an object: {path}"
                    )
                return payload
            process = self._require_process()
            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(
                    "SAM3D preload service exited before producing "
                    f"{path.name} (code {return_code}): {self._log_tail()}"
                )
            time.sleep(0.05)
        raise RuntimeError(
            "SAM3D preload service exceeded "
            f"{self._runtime.timeout_seconds:.1f}s timeout"
        )

    def _require_workspace(self) -> Path:
        if self._workspace is None:
            raise RuntimeError("SAM3D preload service has not started")
        return self._workspace

    def _require_process(self) -> subprocess.Popen[str]:
        if self._process is None:
            raise RuntimeError("SAM3D preload service has not started")
        return self._process

    def _log_tail(self) -> str:
        workspace = self._workspace
        if workspace is None:
            return "<service workspace unavailable>"
        path = workspace / "service.log"
        if self._log_handle is not None:
            self._log_handle.flush()
        if not path.is_file():
            return "<service log unavailable>"
        return path.read_text(encoding="utf-8", errors="replace")[-4000:].strip()


__all__ = ["Sam3DServiceClient"]
