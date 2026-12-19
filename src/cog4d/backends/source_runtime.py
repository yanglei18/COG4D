"""Subprocess boundary for model source trees with incompatible environments.

The COG4D core deliberately does not import Pi3X, SAM3, or SAM3D.  A real
backend validates its declared source checkout and assets, writes a small JSON
job, and invokes a stage-specific worker with the configured Python runtime.
This keeps model loading stage-scoped and leaves the CPU-only package
importable without any vendor dependencies installed.
"""

from __future__ import annotations

import atexit
import functools
import json
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from cog4d.backends.source_provenance import (
    git_source_identity as git_source_identity,
)
from cog4d.backends.source_provenance import inspect_git_source
from cog4d.io.artifacts import sha256_file

LOGGER = logging.getLogger(__name__)

_COG4D_PACKAGE_DIR = Path(__file__).resolve().parents[1]


@functools.cache
def _isolated_package_namespace(package_dir: Path) -> Path:
    """Expose exactly one ``cog4d`` package to a foreign interpreter.

    Adding the package parent directly to ``PYTHONPATH`` is safe for a source
    checkout only by accident.  In a wheel installation that parent is the
    entire ``site-packages`` directory, which can leak ABI-incompatible native
    dependencies from the orchestrator environment into a model worker.  This
    namespace contains only a symlink to COG4D, with a copy fallback for hosts
    where directory symlinks are unavailable.
    """

    source = package_dir.resolve()
    if source.name != "cog4d" or not (source / "__init__.py").is_file():
        raise RuntimeError(f"invalid COG4D package directory: {source}")

    namespace = Path(tempfile.mkdtemp(prefix="cog4d_worker_package_"))
    exposed_package = namespace / "cog4d"
    try:
        exposed_package.symlink_to(source, target_is_directory=True)
    except OSError:
        shutil.copytree(
            source,
            exposed_package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
    atexit.register(shutil.rmtree, namespace, True)
    return namespace


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _optional_string(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _nonempty_string(value, name)


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return MappingProxyType({str(key): item for key, item in value.items()})


@dataclass(frozen=True, slots=True)
class SourceRuntime:
    """Validated runtime declaration for one external model backend."""

    backend_name: str
    source_root: Path
    python_executable: Path
    checkpoint_path: Path
    source_commit: str | None
    source_dirty: bool
    source_fingerprint_sha256: str | None
    source_fingerprint_algorithm: str | None
    allow_dirty_source: bool
    checkpoint_sha256: str | None
    config_hash: str | None
    device: str
    dtype: str
    python_paths: tuple[Path, ...]
    environment: Mapping[str, str]
    work_root: Path | None
    timeout_seconds: float
    keep_worker_artifacts: bool

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, object],
        *,
        backend_name: str,
        required_entrypoints: Sequence[str],
        required_option_paths: Sequence[str] = (),
    ) -> SourceRuntime:
        """Validate source, executable, checkpoint, and backend entrypoints."""

        options = _mapping(cfg.get("options", {}), "backend.options")
        source_root = Path(
            _nonempty_string(cfg.get("source_root"), "backend.source_root")
        ).expanduser()
        checkpoint_path = Path(
            _nonempty_string(cfg.get("checkpoint_path"), "backend.checkpoint_path")
        ).expanduser()
        python_executable = Path(
            _nonempty_string(
                options.get("python_executable"),
                "backend.options.python_executable",
            )
        ).expanduser()

        if not source_root.is_dir():
            raise FileNotFoundError(
                f"backend source_root is not a directory: {source_root}"
            )
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"backend checkpoint_path does not exist: {checkpoint_path}"
            )
        if not python_executable.is_file() or not os.access(python_executable, os.X_OK):
            raise FileNotFoundError(
                "backend python_executable is not an executable file: "
                f"{python_executable}"
            )

        missing_entrypoints = [
            source_root / relative
            for relative in required_entrypoints
            if not (source_root / relative).is_file()
        ]
        if missing_entrypoints:
            rendered = ", ".join(str(path) for path in missing_entrypoints)
            raise FileNotFoundError(
                f"{backend_name} source checkout lacks required entrypoints: {rendered}"
            )

        declared_paths: list[Path] = []
        for option_name in required_option_paths:
            declared = Path(
                _nonempty_string(
                    options.get(option_name),
                    f"backend.options.{option_name}",
                )
            ).expanduser()
            if not declared.exists():
                raise FileNotFoundError(
                    f"backend.options.{option_name} does not exist: {declared}"
                )
            declared_paths.append(declared)

        raw_python_paths = options.get("python_paths", ())
        if not isinstance(raw_python_paths, (list, tuple)):
            raise TypeError("backend.options.python_paths must be a sequence")
        package_namespace = _isolated_package_namespace(_COG4D_PACKAGE_DIR)
        python_paths = [package_namespace, source_root]
        for item in raw_python_paths:
            path = Path(
                _nonempty_string(item, "backend.options.python_paths item")
            ).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"declared Python path does not exist: {path}")
            python_paths.append(path)
        python_paths.extend(
            path if path.is_dir() else path.parent for path in declared_paths
        )

        raw_environment = _mapping(
            options.get("environment", {}), "backend.options.environment"
        )
        environment: dict[str, str] = {}
        for key, value in raw_environment.items():
            normalized_key = _nonempty_string(key, "environment key")
            if normalized_key == "PYTHONPATH":
                raise ValueError(
                    "backend.options.environment.PYTHONPATH is not allowed; "
                    "declare import roots with backend.options.python_paths"
                )
            environment[normalized_key] = _nonempty_string(
                value, f"environment[{key}]"
            )

        work_root_raw = options.get("work_root")
        work_root = None
        if work_root_raw is not None:
            work_root = Path(
                _nonempty_string(work_root_raw, "backend.options.work_root")
            ).expanduser()
            work_root.mkdir(parents=True, exist_ok=True)

        keep_worker_artifacts = options.get("keep_worker_artifacts", False)
        if not isinstance(keep_worker_artifacts, bool):
            raise TypeError("backend.options.keep_worker_artifacts must be boolean")

        declared_checkpoint_sha256 = _optional_string(
            cfg.get("checkpoint_sha256"), "checkpoint_sha256"
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"checkpoint must be a regular file: {checkpoint_path}"
            )
        actual_checkpoint_sha256 = sha256_file(checkpoint_path)
        if (
            declared_checkpoint_sha256 is not None
            and declared_checkpoint_sha256.lower() != actual_checkpoint_sha256
        ):
            raise RuntimeError(
                "declared checkpoint SHA-256 differs from checkpoint contents: "
                f"{checkpoint_path}"
            )
        declared_source_commit = _optional_string(
            cfg.get("source_commit"), "source_commit"
        )
        allow_dirty_source = options.get("allow_dirty_source", False)
        if not isinstance(allow_dirty_source, bool):
            raise TypeError("backend.options.allow_dirty_source must be boolean")
        # Workers receive the collection root. Verify the actual model checkout
        # when all entrypoints belong to a single nested repository. A tracked
        # directory in a monorepo continues to use the monorepo's identity.
        checkout = source_root
        roots = {Path(entry).parts[0] for entry in required_entrypoints}
        if len(roots) == 1:
            candidate = source_root / roots.pop()
            if (candidate / ".git").exists():
                checkout = candidate
        source_state = inspect_git_source(
            checkout,
            declared_source_commit,
            allow_dirty_source=allow_dirty_source,
        )

        return cls(
            backend_name=_nonempty_string(
                cfg.get("name", backend_name), "backend.name"
            ),
            source_root=source_root.resolve(),
            python_executable=python_executable.resolve(),
            checkpoint_path=checkpoint_path.resolve(),
            source_commit=source_state.commit,
            source_dirty=source_state.dirty,
            source_fingerprint_sha256=source_state.fingerprint_sha256,
            source_fingerprint_algorithm=source_state.fingerprint_algorithm,
            allow_dirty_source=allow_dirty_source,
            checkpoint_sha256=actual_checkpoint_sha256,
            config_hash=_optional_string(cfg.get("config_hash"), "config_hash"),
            device=_nonempty_string(cfg.get("device", "cuda"), "backend.device"),
            dtype=_nonempty_string(cfg.get("dtype", "float32"), "backend.dtype"),
            python_paths=tuple(dict.fromkeys(path.resolve() for path in python_paths)),
            environment=MappingProxyType(environment),
            work_root=None if work_root is None else work_root.resolve(),
            timeout_seconds=_positive_float(
                options.get("timeout_seconds", 3600.0),
                "backend.options.timeout_seconds",
            ),
            keep_worker_artifacts=keep_worker_artifacts,
        )

    @contextmanager
    def stage_workspace(self, stage: str) -> Iterator[Path]:
        """Yield one isolated workspace and remove it unless retention is requested."""

        prefix = f"cog4d_{self.backend_name}_{stage}_"
        root = Path(tempfile.mkdtemp(prefix=prefix, dir=self.work_root))
        try:
            yield root
        finally:
            if self.keep_worker_artifacts:
                LOGGER.info("Retained %s worker artifacts at %s", stage, root)
            else:
                shutil.rmtree(root, ignore_errors=True)

    def worker_environment(self) -> dict[str, str]:
        """Build a child-only environment without mutating the caller process."""

        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.update(self.environment)
        environment["PYTHONPATH"] = os.pathsep.join(
            str(path) for path in self.python_paths
        )
        environment.setdefault("PYTHONUNBUFFERED", "1")
        return environment


def worker_script(name: str) -> Path:
    """Resolve a packaged stage worker without importing its model dependencies."""

    normalized = _nonempty_string(name, "worker name")
    if not normalized.replace("_", "").isalnum():
        raise ValueError(f"invalid worker name: {name!r}")
    path = Path(__file__).resolve().parents[1] / "workers" / f"{normalized}.py"
    if not path.is_file():
        raise FileNotFoundError(f"COG4D worker script is missing: {path}")
    return path


def run_worker(
    *,
    runtime: SourceRuntime,
    worker_name: str,
    job: Mapping[str, Any],
    workspace: Path,
) -> Mapping[str, Any]:
    """Run one stage worker and return its validated result envelope."""

    workspace.mkdir(parents=True, exist_ok=True)
    job_path = workspace / "job.json"
    result_path = workspace / "result.json"
    payload = worker_job_payload(runtime=runtime, job=job, workspace=workspace)
    job_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    command = [
        str(runtime.python_executable),
        str(worker_script(worker_name)),
        "--job",
        str(job_path),
        "--result",
        str(result_path),
    ]
    LOGGER.info("Starting %s stage worker", runtime.backend_name)
    try:
        completed = subprocess.run(
            command,
            cwd=runtime.source_root,
            env=runtime.worker_environment(),
            capture_output=True,
            text=True,
            timeout=runtime.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"{runtime.backend_name} worker exceeded "
            f"{runtime.timeout_seconds:.1f}s timeout"
        ) from error
    if completed.returncode != 0:
        stderr_tail = completed.stderr[-4000:].strip()
        raise RuntimeError(
            f"{runtime.backend_name} worker failed with exit code "
            f"{completed.returncode}: {stderr_tail or '<no stderr>'}"
        )
    if not result_path.is_file():
        raise RuntimeError(f"{runtime.backend_name} worker exited without result.json")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise RuntimeError(f"{runtime.backend_name} worker result must be an object")
    if result.get("status") != "success":
        diagnostic = str(result.get("diagnostic_message") or "unknown failure")
        raise RuntimeError(f"{runtime.backend_name} worker failed: {diagnostic}")
    LOGGER.info("Finished %s stage worker", runtime.backend_name)
    return MappingProxyType(result)


def worker_job_payload(
    *,
    runtime: SourceRuntime,
    job: Mapping[str, Any],
    workspace: Path,
) -> dict[str, Any]:
    """Attach the audited runtime declaration to a worker-specific request."""

    return {
        **dict(job),
        "source_root": str(runtime.source_root),
        "checkpoint_path": str(runtime.checkpoint_path),
        "device": runtime.device,
        "dtype": runtime.dtype,
        "python_paths": [str(path) for path in runtime.python_paths],
        "workspace": str(workspace),
    }
