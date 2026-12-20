"""Structured source-checkout provenance shared by external backends."""

from __future__ import annotations

from dataclasses import dataclass

from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    validate_schema_version,
    validate_sha256,
)

SOURCE_CHECKOUT_PROVENANCE_SCHEMA_VERSION = (
    "cog4d_source_checkout_provenance_v1"
)


@dataclass(frozen=True, slots=True)
class SourceCheckoutProvenance(JsonContract):
    """Identity of an auxiliary Git checkout used by one backend."""

    name: str
    commit: str
    dirty: bool = False
    fingerprint_sha256: str | None = None
    fingerprint_algorithm: str | None = None
    schema_version: str = SOURCE_CHECKOUT_PROVENANCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_schema_version(
            self.schema_version,
            SOURCE_CHECKOUT_PROVENANCE_SCHEMA_VERSION,
        )
        if not self.name.strip() or not self.commit.strip():
            raise ContractError("source checkout name and commit must be non-empty")
        if not isinstance(self.dirty, bool):
            raise ContractError("source checkout dirty must be boolean")
        if (self.fingerprint_sha256 is None) != (self.fingerprint_algorithm is None):
            raise ContractError(
                "source checkout fingerprint digest and algorithm must be paired"
            )
        if self.dirty and self.fingerprint_sha256 is None:
            raise ContractError("dirty source checkout requires a fingerprint")
        if self.fingerprint_sha256 is not None:
            validate_sha256(self.fingerprint_sha256, "fingerprint_sha256")
        if (
            self.fingerprint_algorithm is not None
            and not self.fingerprint_algorithm.strip()
        ):
            raise ContractError("fingerprint_algorithm must be non-empty")
