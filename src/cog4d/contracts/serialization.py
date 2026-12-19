"""Strict JSON helpers shared by persisted, versioned COG4D contracts."""

from __future__ import annotations

import json
import math
import types
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from enum import Enum
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import (
    Any,
    Literal,
    Self,
    TypeAlias,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


class ContractError(ValueError):
    """Raised when a contract cannot be validated or decoded."""


@lru_cache(maxsize=128)
def _field_types(cls: type[Any]) -> dict[str, Any]:
    # Resolve forward references once per schema, never cache decoded values.
    return get_type_hints(cls)


class JsonContract:
    """Mixin for strict dataclass-to-JSON serialization.

    Subclasses must be dataclasses. Unknown fields are rejected during decode,
    and each top-level contract validates its own exact schema version.
    """

    def to_dict(self) -> dict[str, JsonValue]:
        if not is_dataclass(self):
            raise TypeError("JsonContract subclasses must be dataclasses")
        result: dict[str, JsonValue] = {}
        for item in fields(self):
            if item.metadata.get("json", True):
                result[item.name] = _encode_value(getattr(self, item.name))
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        if not isinstance(data, Mapping):
            raise ContractError(f"{cls.__name__} must decode from a mapping")
        dataclass_fields = {
            item.name: item
            for item in fields(cls)  # type: ignore[arg-type]
            if item.init
        }
        unknown = sorted(set(data) - set(dataclass_fields))
        if unknown:
            raise ContractError(f"unknown {cls.__name__} fields: {', '.join(unknown)}")
        if "schema_version" in dataclass_fields and "schema_version" not in data:
            raise ContractError(
                f"missing required {cls.__name__} field: schema_version"
            )
        # Dataclass types are hashable at runtime.
        hints = _field_types(cls)  # type: ignore[arg-type]
        values: dict[str, object] = {}
        for name, item in dataclass_fields.items():
            if name in data:
                values[name] = _decode_value(hints[name], data[name], name)
            elif item.default is MISSING and item.default_factory is MISSING:
                raise ContractError(f"missing required {cls.__name__} field: {name}")
        try:
            return cls(**values)
        except (TypeError, ValueError) as error:
            raise ContractError(f"invalid {cls.__name__}: {error}") from error

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(),
            indent=indent,
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, payload: str | bytes | bytearray) -> Self:
        try:
            data = json.loads(payload, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ContractError) as error:
            raise ContractError(f"invalid JSON: {error}") from error
        if not isinstance(data, dict):
            raise ContractError(f"{cls.__name__} JSON root must be an object")
        return cls.from_dict(data)

    def write_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def read_json(cls, path: str | Path) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def canonical_json_bytes(value: JsonContract | Mapping[str, object]) -> bytes:
    """Encode a contract or mapping deterministically for cache keys."""

    data: object = value.to_dict() if isinstance(value, JsonContract) else value
    encoded = _encode_value(data)
    return json.dumps(
        encoded, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def json_sha256(value: JsonContract | Mapping[str, object]) -> str:
    return sha256(canonical_json_bytes(value)).hexdigest()


def validate_schema_version(actual: str, expected: str) -> None:
    if actual != expected:
        raise ContractError(
            f"unsupported schema_version {actual!r}; expected {expected!r}"
        )


def validate_sha256(value: str, field_name: str = "sha256") -> None:
    digest = value.lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ContractError(f"{field_name} must be a 64-character hex digest")


def _encode_value(value: object) -> JsonValue:
    if isinstance(value, Enum):
        return _encode_value(value.value)
    if isinstance(value, np.generic):
        return _encode_value(value.item())
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError("JSON numbers must be finite")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, JsonContract):
        return value.to_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _encode_value(getattr(value, item.name))
            for item in fields(value)
            if item.metadata.get("json", True)
        }
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            result[key] = _encode_value(item)
        return result
    if isinstance(value, tuple | list):
        return [_encode_value(item) for item in value]
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def _reject_json_constant(value: str) -> None:
    raise ContractError(f"non-finite JSON constant is forbidden: {value}")


def _decode_value(annotation: object, value: object, path: str) -> object:
    if annotation in {Any, object}:
        return value
    if annotation is type(None):
        if value is None:
            return None
        raise ContractError(f"{path} must be null")

    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin in {Union, types.UnionType}:
        errors: list[str] = []
        for option in arguments:
            try:
                return _decode_value(option, value, path)
            except (ContractError, TypeError, ValueError) as error:
                errors.append(str(error))
        raise ContractError(f"{path} does not match its union type: {errors}")
    if origin is Literal:
        if value not in arguments:
            raise ContractError(f"{path} must be one of {arguments!r}")
        return value
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise ContractError(f"{path} must be an array")
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return tuple(
                _decode_value(arguments[0], item, f"{path}[{index}]")
                for index, item in enumerate(value)
            )
        if len(value) != len(arguments):
            raise ContractError(f"{path} must contain {len(arguments)} items")
        return tuple(
            _decode_value(expected, item, f"{path}[{index}]")
            for index, (expected, item) in enumerate(zip(arguments, value, strict=True))
        )
    if origin is list:
        if not isinstance(value, list):
            raise ContractError(f"{path} must be an array")
        item_type = arguments[0] if arguments else object
        return [
            _decode_value(item_type, item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if origin in {dict, Mapping}:
        if not isinstance(value, Mapping):
            raise ContractError(f"{path} must be an object")
        key_type, value_type = arguments or (str, object)
        if key_type is not str:
            raise ContractError(f"{path} only supports string object keys")
        return {
            str(key): _decode_value(value_type, item, f"{path}.{key}")
            for key, item in value.items()
        }

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        try:
            return annotation(value)
        except ValueError as error:
            raise ContractError(f"invalid {path}: {value!r}") from error
    if isinstance(annotation, type) and issubclass(annotation, JsonContract):
        if not isinstance(value, Mapping):
            raise ContractError(f"{path} must be an object")
        return annotation.from_dict(value)
    if annotation is Path:
        if not isinstance(value, str):
            raise ContractError(f"{path} must be a path string")
        return Path(value)
    if annotation is bool:
        if not isinstance(value, bool):
            raise ContractError(f"{path} must be boolean")
        return value
    if annotation is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ContractError(f"{path} must be an integer")
        return value
    if annotation is float:
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ContractError(f"{path} must be numeric")
        result = float(value)
        if not math.isfinite(result):
            raise ContractError(f"{path} must be finite")
        return result
    if annotation is str:
        if not isinstance(value, str):
            raise ContractError(f"{path} must be a string")
        return value
    raise TypeError(f"unsupported annotation {annotation!r} at {path}")
