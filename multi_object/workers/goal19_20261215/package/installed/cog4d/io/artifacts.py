"""Atomic writers and content hashing for versioned pipeline artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray


class _HashingWriter:
    """Forward file writes while computing the exact persisted byte digest."""

    def __init__(self, handle: Any, digest: Any) -> None:
        self._handle = handle
        self._digest = digest

    def write(self, value: bytes) -> int:
        self._digest.update(value)
        return cast(int, self._handle.write(value))

    def flush(self) -> None:
        self._handle.flush()

    def tell(self) -> int:
        return cast(int, self._handle.tell())


def safe_artifact_path(root: Path, relative_path: str) -> Path:
    """Resolve an artifact path inside ``root`` before any write occurs."""

    if not relative_path or Path(relative_path).is_absolute():
        raise ValueError("Artifact path must be a non-empty relative path")
    resolved_root = root.resolve()
    candidate = (resolved_root / relative_path).resolve()
    if candidate == resolved_root or resolved_root not in candidate.parents:
        raise ValueError(f"Artifact escapes output root: {relative_path}")
    return candidate


def sha256_file(path: Path) -> str:
    """Hash the current file contents without metadata-based memoization."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_hash(payload: Any) -> str:
    """Hash a JSON-compatible payload using a stable encoding."""

    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _atomic_replace(path: Path, temporary: Path) -> None:
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically commit a UTF-8 JSON document."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _atomic_replace(path, temporary)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def write_npy(path: Path, array: NDArray[Any]) -> str:
    """Atomically write an array and return its in-stream SHA-256 digest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as handle:
        writer = _HashingWriter(handle, digest)
        np.save(writer, array, allow_pickle=False)
        writer.flush()
    _atomic_replace(path, temporary)
    return digest.hexdigest()


def load_npy(path: Path) -> NDArray[Any]:
    with path.open("rb") as handle:
        return cast(NDArray[Any], np.load(handle, allow_pickle=False))
