"""Typed Registry/Factory for the three external backend boundaries."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Generic, Literal, TypeVar, cast

from cog4d.backends.base import (
    DenseMatcherBackend,
    ObjectCompletionBackend,
    SceneGeometryBackend,
    VideoTrackerBackend,
)

BackendKind = Literal["geometry", "tracking", "completion", "matching"]
BackendT = TypeVar("BackendT")
BackendClass = type[BackendT]


class BackendRegistry(Generic[BackendT]):
    """Register named cfg-constructed implementations for one backend kind."""

    def __init__(self, kind: BackendKind) -> None:
        self._kind = kind
        self._implementations: dict[str, BackendClass[BackendT]] = {}

    @property
    def kind(self) -> BackendKind:
        """Return the backend kind owned by this registry."""

        return self._kind

    def register(
        self,
        name: str,
        implementation: BackendClass[BackendT],
    ) -> BackendClass[BackendT]:
        """Register a backend class, rejecting ambiguous replacements."""

        normalized_name = _normalize_name(name)
        if normalized_name in self._implementations:
            raise ValueError(
                f"Backend {normalized_name!r} is already registered for "
                f"kind {self._kind!r}."
            )
        self._implementations[normalized_name] = implementation
        return implementation

    def decorator(
        self,
        name: str,
    ) -> Callable[[BackendClass[BackendT]], BackendClass[BackendT]]:
        """Return a class decorator that preserves the registered class."""

        def register_class(
            implementation: BackendClass[BackendT],
        ) -> BackendClass[BackendT]:
            return self.register(name, implementation)

        return register_class

    def create(self, name: str, cfg: Mapping[str, Any]) -> BackendT:
        """Instantiate a backend using an immutable defensive config copy."""

        normalized_name = _normalize_name(name)
        try:
            implementation = self._implementations[normalized_name]
        except KeyError as error:
            choices = ", ".join(self.names()) or "<none>"
            raise KeyError(
                f"Unknown {self._kind} backend {normalized_name!r}; "
                f"available backends: {choices}."
            ) from error
        frozen_cfg = cast(Mapping[str, Any], _freeze_value(cfg))
        constructor = cast(Callable[[Mapping[str, Any]], BackendT], implementation)
        return constructor(frozen_cfg)

    def names(self) -> tuple[str, ...]:
        """Return registered names in stable lexical order."""

        return tuple(sorted(self._implementations))


GEOMETRY_BACKENDS = BackendRegistry[SceneGeometryBackend]("geometry")
TRACKING_BACKENDS = BackendRegistry[VideoTrackerBackend]("tracking")
COMPLETION_BACKENDS = BackendRegistry[ObjectCompletionBackend]("completion")
MATCHING_BACKENDS = BackendRegistry[DenseMatcherBackend]("matching")

_REGISTRIES: Mapping[BackendKind, BackendRegistry[Any]] = MappingProxyType(
    {
        "geometry": GEOMETRY_BACKENDS,
        "tracking": TRACKING_BACKENDS,
        "completion": COMPLETION_BACKENDS,
        "matching": MATCHING_BACKENDS,
    }
)


def register_backend(
    kind: BackendKind,
    name: str,
) -> Callable[[BackendClass[BackendT]], BackendClass[BackendT]]:
    """Register a cfg-only backend implementation for one supported kind."""

    registry = _get_registry(kind)
    return cast(
        Callable[[BackendClass[BackendT]], BackendClass[BackendT]],
        registry.decorator(name),
    )


def create_backend(
    kind: BackendKind,
    name: str,
    cfg: Mapping[str, Any],
) -> (
    SceneGeometryBackend
    | VideoTrackerBackend
    | ObjectCompletionBackend
    | DenseMatcherBackend
):
    """Create a named backend without importing model-specific dependencies."""

    return cast(
        SceneGeometryBackend
        | VideoTrackerBackend
        | ObjectCompletionBackend
        | DenseMatcherBackend,
        _get_registry(kind).create(name, cfg),
    )


def available_backends(kind: BackendKind) -> tuple[str, ...]:
    """List available implementations for a supported backend kind."""

    return _get_registry(kind).names()


def _get_registry(kind: BackendKind) -> BackendRegistry[Any]:
    try:
        return _REGISTRIES[kind]
    except KeyError as error:
        choices = ", ".join(_REGISTRIES)
        raise ValueError(
            f"Unsupported backend kind {kind!r}; expected one of: {choices}."
        ) from error


def _normalize_name(name: str) -> str:
    normalized_name = name.strip().lower()
    if not normalized_name:
        raise ValueError("Backend name must not be empty.")
    return normalized_name


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_value(item) for key, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(_freeze_value(item) for item in value)
    return value
