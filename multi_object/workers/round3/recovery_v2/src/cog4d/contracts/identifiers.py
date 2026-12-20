"""Identifier validation shared by contracts that become artifact paths."""

from __future__ import annotations

from cog4d.contracts.serialization import ContractError


def validate_path_component(value: str, name: str) -> None:
    """Require one trimmed, traversal-free portable path component."""

    if not isinstance(value, str) or not value or value.strip() != value:
        raise ContractError(f"{name} must be a non-empty trimmed string")
    if value in {".", ".."} or any(
        character.isspace() or character in "/\\\x00" for character in value
    ):
        raise ContractError(
            f"{name} must be a single path-safe component without whitespace"
        )
