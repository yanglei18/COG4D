"""Stage-scoped lifecycle helpers for optional heavyweight backends."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol, TypeVar, runtime_checkable


@runtime_checkable
class BackendLifecycle(Protocol):
    """Optional resource-release interface for model backends."""

    def close(self) -> None:
        """Release model, worker, and accelerator resources owned by the backend."""

        ...


BackendT = TypeVar("BackendT")


def close_backend(backend: object) -> None:
    """Close a backend when it implements :class:`BackendLifecycle`."""

    if isinstance(backend, BackendLifecycle):
        backend.close()


@contextmanager
def managed_backend(backend: BackendT) -> Iterator[BackendT]:
    """Scope one backend to a pipeline stage and always release its resources."""

    try:
        yield backend
    finally:
        close_backend(backend)
