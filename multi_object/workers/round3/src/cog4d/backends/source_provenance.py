"""Fail-closed Git checkout identity and dirty-tree fingerprinting."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cog4d.io.artifacts import sha256_file

SOURCE_FINGERPRINT_ALGORITHM = "git-recursive-diff-untracked-sha256-v2"
_IGNORED_UNTRACKED_COMPONENTS = frozenset(
    {
        ".cache",
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "venv",
    }
)
_IGNORED_UNTRACKED_NAMES = frozenset({".DS_Store"})
_IGNORED_UNTRACKED_SUFFIXES = frozenset({".pyc", ".pyo"})


@dataclass(frozen=True, slots=True)
class GitSourceState:
    """Auditable identity of one Git checkout at backend construction time."""

    commit: str
    dirty: bool
    fingerprint_sha256: str | None = None
    fingerprint_algorithm: str | None = None


@dataclass(frozen=True, slots=True)
class _CheckoutSnapshot:
    path: Path
    relative_path: Path
    commit: str
    expected_commit: str | None
    tracked_patch: bytes
    untracked_paths: tuple[Path, ...]
    submodules: tuple[_CheckoutSnapshot, ...]
    dirty: bool


def _run_git(path: Path, arguments: Sequence[str]) -> bytes:
    """Run a read-only Git query and fail closed on every inspection error."""

    try:
        result = subprocess.run(
            ["git", "-C", str(path), *arguments],
            check=True,
            capture_output=True,
            timeout=30.0,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"failed to inspect Git source checkout {path}: git {' '.join(arguments)}"
        ) from error
    return result.stdout


def _ignore_untracked(path: Path) -> bool:
    return (
        path.name in _IGNORED_UNTRACKED_NAMES
        or path.suffix in _IGNORED_UNTRACKED_SUFFIXES
        or any(
            component in _IGNORED_UNTRACKED_COMPONENTS
            or component.endswith(".egg-info")
            for component in path.parts
        )
    )


def _expand_untracked_directory(root: Path, relative: Path) -> tuple[Path, ...]:
    expanded: list[Path] = []
    absolute = root / relative
    for directory, names, filenames in os.walk(absolute, followlinks=False):
        directory_path = Path(directory)
        names[:] = sorted(
            name
            for name in names
            if not _ignore_untracked((directory_path / name).relative_to(root))
        )
        for filename in sorted(filenames):
            candidate = (directory_path / filename).relative_to(root)
            if not _ignore_untracked(candidate):
                expanded.append(candidate)
    return tuple(expanded)


def _untracked_paths(path: Path) -> tuple[Path, ...]:
    output = _run_git(
        path,
        ("ls-files", "--others", "--exclude-standard", "-z"),
    )
    relative_paths: set[Path] = set()
    for raw in output.split(b"\0"):
        if not raw:
            continue
        relative = Path(os.fsdecode(raw))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Git returned an unsafe untracked path: {relative}")
        if _ignore_untracked(relative):
            continue
        absolute = path / relative
        if absolute.is_dir() and not absolute.is_symlink():
            relative_paths.update(_expand_untracked_directory(path, relative))
        else:
            relative_paths.add(relative)
    return tuple(sorted(relative_paths, key=lambda item: item.as_posix()))


def _submodule_paths(path: Path) -> tuple[Path, ...]:
    gitmodules = path / ".gitmodules"
    if not gitmodules.exists():
        return ()
    if not gitmodules.is_file():
        raise RuntimeError(f"Git submodule declaration is not a file: {gitmodules}")
    output = _run_git(
        path,
        ("config", "--file", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$"),
    )
    paths: set[Path] = set()
    for line in output.splitlines():
        _, separator, raw_path = line.partition(b" ")
        relative = Path(os.fsdecode(raw_path.strip()))
        if not separator or not relative.parts:
            raise RuntimeError(f"invalid submodule declaration in {gitmodules}")
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"unsafe submodule path in {gitmodules}: {relative}")
        if relative in paths:
            raise RuntimeError(f"duplicate submodule path in {gitmodules}: {relative}")
        paths.add(relative)
    if not paths:
        raise RuntimeError(f"Git submodule declaration contains no paths: {gitmodules}")
    return tuple(sorted(paths, key=lambda item: item.as_posix()))


def _gitlink_commit(path: Path, relative: Path) -> str:
    output = _run_git(
        path,
        ("ls-files", "--stage", "-z", "--", relative.as_posix()),
    )
    records = tuple(record for record in output.split(b"\0") if record)
    if len(records) != 1:
        raise RuntimeError(
            f"submodule has no unique Git index entry: {path / relative}"
        )
    metadata, separator, _ = records[0].partition(b"\t")
    fields = metadata.split()
    if not separator or len(fields) != 3 or fields[0] != b"160000" or fields[2] != b"0":
        raise RuntimeError(
            f"submodule has an invalid Git index entry: {path / relative}"
        )
    return fields[1].decode("ascii")


def _inspect_checkout(
    path: Path,
    *,
    relative_path: Path,
    expected_commit: str | None,
    visited: set[Path],
) -> _CheckoutSnapshot:
    resolved = path.resolve()
    if resolved in visited:
        raise RuntimeError(f"recursive or duplicate submodule checkout: {resolved}")
    visited.add(resolved)
    top_level = Path(
        os.fsdecode(_run_git(resolved, ("rev-parse", "--show-toplevel")).strip())
    ).resolve()
    if top_level != resolved:
        raise RuntimeError(f"submodule is not initialized as a checkout: {resolved}")
    commit = _run_git(resolved, ("rev-parse", "--verify", "HEAD")).decode().strip()
    if not commit:
        raise RuntimeError(
            f"Git source checkout has an empty HEAD identity: {resolved}"
        )
    tracked_patch = _run_git(
        resolved,
        ("diff", "--binary", "--no-ext-diff", "HEAD", "--"),
    )
    untracked_paths = _untracked_paths(resolved)
    submodules = tuple(
        _inspect_checkout(
            resolved / child,
            relative_path=relative_path / child,
            expected_commit=_gitlink_commit(resolved, child),
            visited=visited,
        )
        for child in _submodule_paths(resolved)
    )
    dirty = bool(
        tracked_patch
        or untracked_paths
        or (expected_commit is not None and commit != expected_commit)
        or any(child.dirty for child in submodules)
    )
    return _CheckoutSnapshot(
        path=resolved,
        relative_path=relative_path,
        commit=commit,
        expected_commit=expected_commit,
        tracked_patch=tracked_patch,
        untracked_paths=untracked_paths,
        submodules=submodules,
        dirty=dirty,
    )


def _update_field(digest: Any, tag: bytes, value: bytes) -> None:
    digest.update(tag)
    digest.update(len(value).to_bytes(8, byteorder="big"))
    digest.update(value)


def _update_snapshot(digest: Any, snapshot: _CheckoutSnapshot) -> None:
    _update_field(digest, b"R", os.fsencode(snapshot.relative_path.as_posix()))
    _update_field(digest, b"C", snapshot.commit.encode("ascii"))
    _update_field(
        digest,
        b"E",
        b""
        if snapshot.expected_commit is None
        else snapshot.expected_commit.encode("ascii"),
    )
    _update_field(digest, b"P", snapshot.tracked_patch)
    for relative in snapshot.untracked_paths:
        absolute = snapshot.path / relative
        encoded_path = os.fsencode(relative.as_posix())
        _update_field(digest, b"U", encoded_path)
        if absolute.is_symlink():
            _update_field(digest, b"L", os.fsencode(os.readlink(absolute)))
        elif absolute.is_file():
            _update_field(digest, b"F", bytes.fromhex(sha256_file(absolute)))
        else:
            raise RuntimeError(
                f"untracked source entry is neither a file nor symlink: {absolute}"
            )
    for child in snapshot.submodules:
        _update_snapshot(digest, child)


def _fingerprint_dirty_source(snapshot: _CheckoutSnapshot) -> str:
    """Hash the complete recursive checkout state without absolute paths."""

    digest = hashlib.sha256()
    digest.update(f"{SOURCE_FINGERPRINT_ALGORITHM}\0".encode())
    _update_snapshot(digest, snapshot)
    return digest.hexdigest()


def inspect_git_source(
    path: Path,
    declared_commit: str | None = None,
    *,
    allow_dirty_source: bool = False,
) -> GitSourceState:
    """Inspect one Git source tree, rejecting dirty state unless opted in."""

    snapshot = _inspect_checkout(
        path,
        relative_path=Path("."),
        expected_commit=None,
        visited=set(),
    )
    head = snapshot.commit
    if not head:
        raise RuntimeError(f"Git source checkout has an empty HEAD identity: {path}")
    if declared_commit is not None and declared_commit != head:
        raise RuntimeError(
            f"declared source commit {declared_commit} differs from live HEAD {head}"
        )
    dirty = snapshot.dirty
    if dirty and not allow_dirty_source:
        raise RuntimeError(
            f"source checkout is dirty: {path}; set "
            "backend.options.allow_dirty_source=true only for an audited run"
        )
    if not dirty:
        return GitSourceState(commit=head, dirty=False)
    return GitSourceState(
        commit=head,
        dirty=True,
        fingerprint_sha256=_fingerprint_dirty_source(snapshot),
        fingerprint_algorithm=SOURCE_FINGERPRINT_ALGORITHM,
    )


def git_source_identity(
    path: Path,
    declared_commit: str | None = None,
    *,
    allow_dirty_source: bool = False,
) -> str:
    """Return the verified live Git HEAD for a clean or explicitly allowed tree."""

    return inspect_git_source(
        path,
        declared_commit,
        allow_dirty_source=allow_dirty_source,
    ).commit
