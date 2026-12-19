"""Opt-in, local SAM3D canonical completion reuse. No pose caching."""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from omegaconf import OmegaConf

from cog4d.backends.source_runtime import SourceRuntime, worker_script
from cog4d.contracts.completion import CanonicalObjectPayload, CompletionRequest
from cog4d.io.artifacts import atomic_write_json, canonical_json_hash, sha256_file

LOGGER = logging.getLogger(__name__)


def model_python_paths(paths: tuple[str, ...]) -> tuple[str, ...]:
    """Omit only SourceRuntime's per-process temporary COG4D package shim."""
    if paths and Path(paths[0]).name.startswith("cog4d_worker_package_"):
        return paths[1:]
    return paths


def _directory(value: object) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("SAM3D cache paths must be nonempty strings")
    return Path(value).expanduser().resolve()


def _dino_files(node: object, runtime: SourceRuntime) -> set[Path]:
    """Fingerprint explicitly configured local DINO files, never a user hub cache."""
    if isinstance(node, dict) and str(node.get("_target_")).endswith(".dino.Dino"):
        model = node.get("dino_model", "dinov2_vitb14")
        kwargs = node.get("backbone_kwargs") or {}
        if (
            not isinstance(model, str)
            or not re.fullmatch(r"dinov2_[a-zA-Z0-9_]+", model)
            or not isinstance(kwargs, dict)
            or "weights" in kwargs
        ):
            raise ValueError("Unsupported DINO model or weight override")
        env = runtime.worker_environment()
        root = _directory(env.get("COG4D_MODEL_ROOT") or env.get("SAM4D_MODEL_ROOT"))
        folder = root / "dinov2"
        if root == root.parent or not folder.resolve().is_relative_to(root):
            raise ValueError("Invalid local model root for DINO")
        weight = folder / f"{model}_pretrain.pth"
        if not weight.is_file():
            matches = sorted(folder.glob(f"{model}*_pretrain.pth"))
            if not matches:
                raise ValueError(f"Missing local DINO weights for {model}")
            weight = matches[0]
        repo = folder / "repo"
        if not repo.resolve().is_relative_to(root):
            raise ValueError("Untrusted DINO repository")
        files = {weight, repo / "hubconf.py", *repo.rglob("*.py")}
        if any(not p.resolve().is_relative_to(root) or not p.is_file() for p in files):
            raise ValueError("Untrusted or missing DINO files")
        return files
    paths: set[Path] = set()
    if isinstance(node, dict | list):
        for item in node.values() if isinstance(node, dict) else node:
            paths.update(_dino_files(item, runtime))
    return paths


def _model_files(runtime: SourceRuntime, model_root: object) -> set[Path]:
    """Read only explicit SAM3D config and weight bindings, without interpolation."""
    config = runtime.checkpoint_path
    roots = [config.parent, runtime.source_root]
    if model_root is not None:
        roots.append(_directory(model_root))
    if any(root == root.parent or not root.is_dir() for root in roots):
        raise ValueError("SAM3D requires specific trusted model directories")
    if config.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("SAM3D cache requires a YAML model configuration")
    raw = OmegaConf.to_container(OmegaConf.load(config), resolve=False)
    if not isinstance(raw, dict) or not any(
        str(k).endswith("_ckpt_path") and v for k, v in raw.items()
    ):
        raise ValueError("SAM3D model has no explicit weight bindings")
    paths = {config}
    for name, value in raw.items():
        if not isinstance(name, str) or value is None or not name.endswith("_path"):
            continue
        if (
            not name.endswith(("_config_path", "_ckpt_path"))
            or not isinstance(value, str)
            or "${" in value
        ):
            raise ValueError(f"Unsupported SAM3D model binding: {name}")
        path = config.parent / value
        if (
            not any(path.is_relative_to(root) for root in roots)
            or not any(path.resolve().is_relative_to(root) for root in roots)
            or not path.is_file()
        ):
            raise ValueError(f"Untrusted or missing SAM3D model binding: {name}")
        paths.add(path)
        if name.endswith("_config_path"):
            nested = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
            paths.update(_dino_files(nested, runtime))
    return paths


class Sam3DCompletionCache:
    """Hash weights once per backend lifetime, then reject in-process changes."""

    def __init__(
        self,
        runtime: SourceRuntime,
        directory: object,
        model_root: object,
        artifact_root: Path | None,
        preload: bool,
    ) -> None:
        self.root = _directory(directory)
        self.artifact_root = artifact_root
        if artifact_root and self.root.is_relative_to(artifact_root):
            raise ValueError("Use a SAM3D cache directory outside the run")
        paths = _model_files(runtime, model_root)
        paths.update(
            worker_script(name)
            for name in ("sam3d_worker", "sam3d_service_worker", "common")
        )
        paths.add(Path(__file__).with_name("sam3d.py"))
        paths.add(Path(__file__).resolve().parents[1] / "adapters" / "sam3d.py")
        self.stats = {p: p.stat() for p in paths}
        files = {str(p): sha256_file(p) for p in paths}
        if files[str(runtime.checkpoint_path)] != runtime.checkpoint_sha256:
            raise ValueError("SAM3D configuration changed during initialization")
        self.model = canonical_json_hash(
            {
                "files": files,
                "source": runtime.source_commit,
                "dirty_fingerprint": runtime.source_fingerprint_sha256,
                "python": str(runtime.python_executable),
                "paths": model_python_paths(tuple(map(str, runtime.python_paths))),
                "environment": dict(runtime.environment),
                "device": runtime.device,
                "dtype": runtime.dtype,
                "preload": preload,
            }
        )
        self.root.mkdir(parents=True, exist_ok=True)

    def _check_files(self) -> None:
        for path, original in self.stats.items():
            now = path.stat()
            if (now.st_ino, now.st_size, now.st_ctime_ns, now.st_mtime_ns) != (
                original.st_ino,
                original.st_size,
                original.st_ctime_ns,
                original.st_mtime_ns,
            ):
                raise RuntimeError(f"SAM3D model changed, restart the backend: {path}")

    def complete(
        self,
        request: CompletionRequest,
        job: dict[str, Any],
        compute: Callable[[Path], Mapping[str, Any]],
        load: Callable[[CompletionRequest, Mapping[str, Any]], CanonicalObjectPayload],
    ) -> CanonicalObjectPayload:
        import fcntl

        # The adapter has already rehashed every RGB, mask and pointmap. Do not
        # key on workspace names, which change between independent output roots.
        identity = {
            "schema": "sam3d_completion_cache_v2",
            "model": self.model,
            "sequence_id": request.sequence_id,
            "checkpoint_id": request.checkpoint_id,
            "request_seed": request.random_seed,
            **job,
            "candidates": [
                {k: v for k, v in row.items() if not k.endswith("_path")}
                for row in job["candidates"]
            ],
        }
        key = canonical_json_hash(identity)
        entry = self.root / key
        with (self.root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._check_files()
            hit = entry.exists()
            if hit:
                data = json.loads((entry / "receipt.json").read_text())
                if not isinstance(data, dict):
                    raise ValueError("Invalid SAM3D cache receipt")
                digest = data.pop("sha256", None)
                if (
                    canonical_json_hash(data) != digest
                    or data.get("identity") != identity
                ):
                    raise ValueError("Invalid SAM3D cache receipt")
                artifact = entry / "object.npz"
                if sha256_file(artifact) != data["artifact_sha256"]:
                    raise ValueError("SAM3D cached mesh or transform hash mismatch")
                result = dict(data["result"], artifact_path=str(artifact))
                if result.get("actual_reference_frame") not in {
                    c.frame_id for c in request.candidates
                }:
                    raise ValueError("SAM3D cached an unrequested reference")
                payload = load(request, result)
            else:
                with TemporaryDirectory(dir=self.root) as tmp:
                    result = dict(compute(Path(tmp)))
                    self._check_files()
                    if result.get("actual_reference_frame") not in {
                        c.frame_id for c in request.candidates
                    }:
                        raise ValueError("SAM3D returned an unrequested reference")
                    staging = Path(tmp) / "entry"
                    staging.mkdir()
                    artifact = staging / "object.npz"
                    shutil.copyfile(result.pop("artifact_path"), artifact)
                    payload = load(request, dict(result, artifact_path=str(artifact)))
                    data = {
                        "identity": identity,
                        "artifact_sha256": sha256_file(artifact),
                        "result": result,
                    }
                    digest = canonical_json_hash(data)
                    atomic_write_json(
                        staging / "receipt.json", dict(data, sha256=digest)
                    )
                    staging.rename(entry)
            action = "cache_hit" if hit else "inference"
            atomic_write_json(
                self.root / "events" / f"{uuid4().hex}.json",
                {
                    "action": action,
                    "key": key,
                    "receipt_sha256": digest,
                    "logical_job_key": request.logical_job_key,
                    "artifact_root": str(self.artifact_root)
                    if self.artifact_root
                    else None,
                },
            )
            LOGGER.info("SAM3D %s track=%s key=%s", action, request.track_uid, key)
            return payload
