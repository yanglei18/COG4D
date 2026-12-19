"""Track-level orchestration for one logical canonical completion per track."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cog4d.backends.base import ObjectCompletionBackend
from cog4d.completion.artifacts import commit_canonical_mesh
from cog4d.config import BackendConfig, PipelineConfig
from cog4d.contracts import (
    AttemptStatus,
    BackendProvenance,
    CanonicalMeshRecord,
    CanonicalObjectRecord,
    CompletionAttempt,
    CompletionCandidate,
    CompletionManifest,
    CompletionRequest,
    CompletionStatus,
    FileArtifact,
    completion_job_key,
    json_sha256,
)
from cog4d.contracts.completion import (
    COMPLETION_MANIFEST_SCHEMA_VERSION_V2,
    COMPLETION_REQUEST_SCHEMA_VERSION_V2,
    SEED_POLICY_VERSION,
)
from cog4d.decomposition.pipeline import DecompositionResult
from cog4d.io import json_contract_artifact


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _checkpoint_id(config: BackendConfig) -> str:
    return config.checkpoint_sha256 or config.source_commit or config.name


def _mesh_record(
    committed: dict[str, Any],
    *,
    coordinate: Any,
) -> CanonicalMeshRecord:
    mesh = committed["mesh"]
    metadata = committed["metadata"]
    return CanonicalMeshRecord(
        artifact=FileArtifact(
            path=mesh["path"],
            sha256=mesh["sha256"],
            media_type="model/ply",
            byte_count=mesh["size_bytes"],
        ),
        metadata_artifact=FileArtifact(
            path=metadata["path"],
            sha256=metadata["sha256"],
            media_type="application/json",
            byte_count=metadata["size_bytes"],
        ),
        vertex_count=committed["vertex_count"],
        face_count=committed["face_count"],
        coordinate=coordinate,
        vertex_color_format="rgb_uint8",
        face_indexing="zero_based_triangles",
        bounds_min=tuple(committed["bounds_min"]),
        bounds_max=tuple(committed["bounds_max"]),
        conversion_from_raw_version=coordinate.conversion_version,
    )


def _validate_runtime_provenance(
    actual: BackendProvenance,
    configured: BackendProvenance,
    *,
    allow_dirty_source: bool = False,
) -> None:
    """Bind a result to its config and enforce the dirty-source policy."""

    mismatches: list[str] = []
    for name in (
        "name",
        "checkpoint_id",
        "checkpoint_sha256",
        "config_hash",
        "device",
        "dtype",
    ):
        if getattr(actual, name) != getattr(configured, name):
            mismatches.append(
                f"{name}={getattr(actual, name)!r} "
                f"(expected {getattr(configured, name)!r})"
            )
    expected_source = configured.source_commit
    if actual.source_commit is None:
        mismatches.append("source_commit=None (worker must report live Git HEAD)")
    elif expected_source is not None and actual.source_commit != expected_source:
        mismatches.append(
            f"source_commit={actual.source_commit!r} (expected {expected_source!r})"
        )
    if actual.source_dirty and not allow_dirty_source:
        mismatches.append(
            "source_dirty=True (backend.options.allow_dirty_source is false)"
        )
    if actual.source_dirty and (
        actual.source_fingerprint_sha256 is None
        or actual.source_fingerprint_algorithm is None
    ):
        mismatches.append("dirty source omitted its deterministic fingerprint")
    if mismatches:
        raise ValueError(
            "completion result provenance differs from configured backend: "
            + "; ".join(mismatches)
        )


def build_completion_request(
    *,
    sequence_id: str,
    track_id: int,
    track_uid: str,
    candidates: tuple[CompletionCandidate, ...],
    preferred_reference_frame: str,
    random_seed: int,
    config_hash: str,
    checkpoint_id: str,
) -> CompletionRequest:
    """Use the same input identity for baseline and single-view proposals."""
    input_hash = json_sha256(
        {
            "sequence_id": sequence_id,
            "track_uid": track_uid,
            "candidates": [candidate.to_dict() for candidate in candidates],
        }
    )
    logical_key = completion_job_key(
        track_uid=track_uid,
        input_hash=input_hash,
        config_hash=config_hash,
        checkpoint_id=checkpoint_id,
        random_seed=random_seed,
    )
    return CompletionRequest(
        schema_version=COMPLETION_REQUEST_SCHEMA_VERSION_V2,
        random_seed=random_seed,
        sequence_id=sequence_id,
        track_id=track_id,
        track_uid=track_uid,
        logical_job_key=logical_key,
        candidates=candidates,
        preferred_reference_frame=preferred_reference_frame,
        input_hash=input_hash,
        config_hash=config_hash,
        checkpoint_id=checkpoint_id,
        requires_artifacts=True,
    )


def configured_backend(
    backend_config: BackendConfig, config_hash: str
) -> BackendProvenance:
    return BackendProvenance(
        name=backend_config.name,
        source_commit=backend_config.source_commit,
        checkpoint_id=_checkpoint_id(backend_config),
        checkpoint_sha256=backend_config.checkpoint_sha256,
        config_hash=config_hash,
        device=backend_config.device,
        dtype=backend_config.dtype,
    )


def run_track_completion(
    *,
    decomposition: DecompositionResult,
    backend: ObjectCompletionBackend,
    backend_config: BackendConfig,
    pipeline_config: PipelineConfig,
    config_hash: str,
    output_root: Path,
) -> CompletionManifest:
    """Complete every selected track and record a terminal row for each job."""

    objects: list[CanonicalObjectRecord] = []
    attempts: list[CompletionAttempt] = []
    selected_track_ids = tuple(sorted(decomposition.completion_candidates))
    track_by_id = {
        track.track_id: track for track in decomposition.track_manifest.tracks
    }
    decision_by_id = {
        decision.track_id: decision
        for decision in decomposition.track_manifest.reference_decisions
    }
    checkpoint_id = _checkpoint_id(backend_config)
    configured_provenance = configured_backend(backend_config, config_hash)
    runtime_provenance: BackendProvenance | None = None
    allow_dirty_source = backend_config.options.get("allow_dirty_source", False)
    if not isinstance(allow_dirty_source, bool):
        raise TypeError("completion backend allow_dirty_source must be boolean")

    for track_id in selected_track_ids:
        track = track_by_id[track_id]
        decision = decision_by_id[track_id]
        candidates = decomposition.completion_candidates[track_id]
        request = build_completion_request(
            sequence_id=decomposition.manifest.sequence_id,
            track_id=track_id,
            track_uid=track.track_uid,
            candidates=candidates,
            preferred_reference_frame=decision.preferred_reference_frame or "",
            random_seed=pipeline_config.random_seed,
            config_hash=config_hash,
            checkpoint_id=checkpoint_id,
        )
        logical_key = request.logical_job_key
        input_hash = request.input_hash
        attempt_id = f"{logical_key}:attempt_0001"
        started_at = _now()
        try:
            payload = backend.complete(request)
            if payload.status is not CompletionStatus.SUCCESS or payload.mesh is None:
                raise ValueError(
                    payload.diagnostic_message or "completion returned no mesh"
                )
            if payload.track_id != track_id or payload.track_uid != track.track_uid:
                raise ValueError(
                    "completion backend returned a different track identity"
                )
            candidate_frame_ids = {candidate.frame_id for candidate in candidates}
            if payload.actual_reference_frame not in candidate_frame_ids:
                raise ValueError(
                    "completion backend returned an unrequested reference frame"
                )
            if payload.backend is None:
                raise ValueError("completion backend omitted result provenance")
            _validate_runtime_provenance(
                payload.backend,
                configured_provenance,
                allow_dirty_source=allow_dirty_source,
            )
            if runtime_provenance is not None and payload.backend != runtime_provenance:
                raise ValueError(
                    "completion backend provenance changed between track requests"
                )
            runtime_provenance = payload.backend
            committed = commit_canonical_mesh(
                output_root,
                track_uid=track.track_uid,
                vertices=payload.mesh.vertices,
                faces=payload.mesh.faces,
                colors=payload.mesh.colors,
                metadata={
                    "random_seed": pipeline_config.random_seed,
                    "seed_policy_version": SEED_POLICY_VERSION,
                    "actual_reference_frame": payload.actual_reference_frame,
                    "coordinate": payload.coordinate.to_dict(),
                    "completion_transform": (
                        payload.transform.to_dict() if payload.transform else None
                    ),
                    "logical_job_key": logical_key,
                },
                min_vertices=pipeline_config.min_mesh_vertices,
                min_faces=pipeline_config.min_mesh_faces,
            )
            objects.append(
                CanonicalObjectRecord(
                    random_seed=pipeline_config.random_seed,
                    track_id=track_id,
                    track_uid=track.track_uid,
                    logical_job_key=logical_key,
                    status=CompletionStatus.SUCCESS,
                    actual_reference_frame=payload.actual_reference_frame,
                    input_hash=input_hash,
                    config_hash=config_hash,
                    checkpoint_id=checkpoint_id,
                    mesh=_mesh_record(committed, coordinate=payload.coordinate),
                    transform=payload.transform,
                )
            )
            attempts.append(
                CompletionAttempt(
                    logical_job_key=logical_key,
                    attempt_id=attempt_id,
                    status=AttemptStatus.SUCCESS,
                    started_at=started_at,
                    finished_at=_now(),
                )
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            message = f"{type(error).__name__}: {error}"
            objects.append(
                CanonicalObjectRecord(
                    random_seed=pipeline_config.random_seed,
                    track_id=track_id,
                    track_uid=track.track_uid,
                    logical_job_key=logical_key,
                    status=CompletionStatus.FAILED,
                    actual_reference_frame=None,
                    input_hash=input_hash,
                    config_hash=config_hash,
                    checkpoint_id=checkpoint_id,
                    diagnostic_message=message,
                )
            )
            attempts.append(
                CompletionAttempt(
                    logical_job_key=logical_key,
                    attempt_id=attempt_id,
                    status=AttemptStatus.FAILED,
                    started_at=started_at,
                    finished_at=_now(),
                    diagnostic_message=message,
                )
            )
            if not pipeline_config.allow_partial_failures:
                raise

    manifest = CompletionManifest(
        schema_version=COMPLETION_MANIFEST_SCHEMA_VERSION_V2,
        sequence_id=decomposition.manifest.sequence_id,
        selected_track_ids=selected_track_ids,
        objects=tuple(objects),
        attempts=tuple(attempts),
        backend=runtime_provenance or configured_provenance,
        input_manifest_sha256=decomposition.manifest.input_manifest_sha256,
        config_hash=config_hash,
    )
    json_contract_artifact(output_root, "completion_manifest.json", manifest)
    return manifest
