"""Executable V1 dataflow for decomposition and track-level completion."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, cast

from cog4d.backends import create_backend, managed_backend
from cog4d.backends.base import (
    ObjectCompletionBackend,
    SceneGeometryBackend,
    VideoTrackerBackend,
)
from cog4d.completion.pipeline import run_track_completion
from cog4d.config import BackendConfig, Cog4DConfig, config_hash
from cog4d.contracts import (
    CompletionManifest,
    CompletionStatus,
    GeometrySequence,
    ObjectQueries,
    RunCounts,
    RunManifest,
    RunStatus,
    SequenceManifest,
    TrackSet,
    json_sha256,
)
from cog4d.decomposition.pipeline import DecompositionResult, run_scene_decomposition
from cog4d.io import file_artifact, json_contract_artifact
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.runtime.inputs import normalize_sequence_inputs
from cog4d.runtime.verify import (
    VerificationReport,
    _verify_run_reusing_stage_report,
    verify_stage_outputs,
)


@dataclass(frozen=True)
class V1RunResult:
    output_root: Path
    run_manifest: RunManifest
    verification: VerificationReport
    geometry: GeometrySequence
    tracks: TrackSet
    decomposition: DecompositionResult
    completion: CompletionManifest


@dataclass(frozen=True, slots=True)
class FoundationBackendResult:
    """Independent foundation outputs with measured wall-clock durations."""

    geometry: GeometrySequence
    tracks: TrackSet
    geometry_duration_seconds: float
    tracking_duration_seconds: float
    wall_duration_seconds: float


def backend_mapping(
    config: BackendConfig,
    semantic_hash: str,
    *,
    option_overrides: Mapping[str, object] | None = None,
) -> Mapping[str, Any]:
    """Translate one immutable backend config into a registry constructor map."""

    options = dict(config.options)
    options.update(option_overrides or {})
    return {
        "name": config.name,
        "kind": config.kind,
        "source_root": config.source_root,
        "source_commit": config.source_commit,
        "checkpoint_path": config.checkpoint_path,
        "checkpoint_sha256": config.checkpoint_sha256,
        "device": config.device,
        "dtype": config.dtype,
        "config_hash": semantic_hash,
        "options": options,
    }


def _run_geometry_backend(
    *,
    sequence: SequenceManifest,
    config: Cog4DConfig,
    semantic_hash: str,
) -> GeometrySequence:
    with managed_backend(
        cast(
            SceneGeometryBackend,
            create_backend(
                "geometry",
                config.geometry.name,
                backend_mapping(config.geometry, semantic_hash),
            ),
        )
    ) as backend:
        return backend.reconstruct(sequence)


def _run_tracking_backend(
    *,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    config: Cog4DConfig,
    semantic_hash: str,
) -> TrackSet:
    with managed_backend(
        cast(
            VideoTrackerBackend,
            create_backend(
                "tracking",
                config.tracking.name,
                backend_mapping(config.tracking, semantic_hash),
            ),
        )
    ) as backend:
        return backend.track(sequence, queries)


def _run_foundation_backends(
    *,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    config: Cog4DConfig,
    semantic_hash: str,
) -> FoundationBackendResult:
    """Run independent geometry and tracking stages with deterministic joining."""

    wall_started = perf_counter()

    def run_geometry() -> tuple[GeometrySequence, float]:
        started = perf_counter()
        result = _run_geometry_backend(
            sequence=sequence,
            config=config,
            semantic_hash=semantic_hash,
        )
        return result, perf_counter() - started

    def run_tracking() -> tuple[TrackSet, float]:
        started = perf_counter()
        result = _run_tracking_backend(
            sequence=sequence,
            queries=queries,
            config=config,
            semantic_hash=semantic_hash,
        )
        return result, perf_counter() - started

    if config.pipeline.foundation_workers == 1:
        geometry, geometry_duration = run_geometry()
        tracks, tracking_duration = run_tracking()
        return FoundationBackendResult(
            geometry=geometry,
            tracks=tracks,
            geometry_duration_seconds=geometry_duration,
            tracking_duration_seconds=tracking_duration,
            wall_duration_seconds=perf_counter() - wall_started,
        )
    with ThreadPoolExecutor(
        max_workers=2,
        thread_name_prefix="cog4d-foundation",
    ) as executor:
        geometry_future = executor.submit(run_geometry)
        tracking_future = executor.submit(run_tracking)
        geometry, geometry_duration = geometry_future.result()
        tracks, tracking_duration = tracking_future.result()
        return FoundationBackendResult(
            geometry=geometry,
            tracks=tracks,
            geometry_duration_seconds=geometry_duration,
            tracking_duration_seconds=tracking_duration,
            wall_duration_seconds=perf_counter() - wall_started,
        )


def run_v1(
    *,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    config: Cog4DConfig,
    output_root: Path | None = None,
    input_base_dir: Path | None = None,
    completion_backend: ObjectCompletionBackend | None = None,
) -> V1RunResult:
    """Run the V1 framework through normalized backend contracts."""

    sequence = normalize_sequence_inputs(sequence, base_dir=input_base_dir)
    queries.validate_against(sequence)
    semantic_hash = config_hash(config)
    root = (output_root or Path(config.pipeline.output_root)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    sequence_ref = json_contract_artifact(
        root, "inputs/sequence_manifest.json", sequence
    )
    queries_ref = json_contract_artifact(root, "inputs/object_queries.json", queries)

    run_started = perf_counter()
    completion_resource = (
        cast(
            ObjectCompletionBackend,
            create_backend(
                "completion",
                config.completion.name,
                backend_mapping(
                    config.completion,
                    semantic_hash,
                    option_overrides={"artifact_root": str(root)},
                ),
            ),
        )
        if completion_backend is None
        else completion_backend
    )
    completion_context = (
        managed_backend(completion_resource)
        if completion_backend is None
        else nullcontext(completion_resource)
    )
    with completion_context as active_completion_backend:
        # Real SAM3D may preload asynchronously here while Pi3X and SAM3 run.
        foundation = _run_foundation_backends(
            sequence=sequence,
            queries=queries,
            config=config,
            semantic_hash=semantic_hash,
        )
        geometry = foundation.geometry
        tracks = foundation.tracks
        decomposition_started = perf_counter()
        decomposition = run_scene_decomposition(
            sequence=sequence,
            queries=queries,
            geometry=geometry,
            tracks=tracks,
            config=config.pipeline,
            config_hash=semantic_hash,
            output_root=root,
        )
        decomposition_duration = perf_counter() - decomposition_started
        completion_started = perf_counter()
        completion = run_track_completion(
            decomposition=decomposition,
            backend=active_completion_backend,
            backend_config=config.completion,
            pipeline_config=config.pipeline,
            config_hash=semantic_hash,
            output_root=root,
        )
        completion_duration = perf_counter() - completion_started

    verification_started = perf_counter()
    stage_report = verify_stage_outputs(root, decomposition.manifest, completion)
    if not stage_report.ok:
        raise RuntimeError(
            "Stage artifact verification failed: " + "; ".join(stage_report.errors)
        )
    scene_ref = file_artifact(
        root,
        root / "scene_decomposition.json",
        media_type="application/json",
    )
    completion_ref = file_artifact(
        root,
        root / "completion_manifest.json",
        media_type="application/json",
    )
    successes = sum(
        item.status is CompletionStatus.SUCCESS for item in completion.objects
    )
    failures = len(completion.objects) - successes
    run_manifest = RunManifest(
        sequence_id=sequence.sequence_id,
        status=RunStatus.SUCCESS,
        counts=RunCounts(
            frames=len(sequence.frames),
            tracks=len(tracks.tracks),
            selected=len(completion.selected_track_ids),
            completion_successes=successes,
            completion_failures=failures,
        ),
        sequence_manifest=sequence_ref,
        object_queries_manifest=queries_ref,
        decomposition_manifest=scene_ref,
        completion_manifest=completion_ref,
        verifier=stage_report.to_contract(),
        input_manifest_sha256=json_sha256(sequence),
        object_queries_sha256=json_sha256(queries),
        config_hash=semantic_hash,
    )
    final_report = _commit_run(root, run_manifest, stage_report)
    verification_duration = perf_counter() - verification_started
    atomic_write_json(
        root / "diagnostics/v1_timings.json",
        {
            "schema_version": "cog4d_v1_timings_v1",
            "foundation_wall_seconds": foundation.wall_duration_seconds,
            "geometry_seconds": foundation.geometry_duration_seconds,
            "tracking_seconds": foundation.tracking_duration_seconds,
            "decomposition_seconds": decomposition_duration,
            "completion_seconds": completion_duration,
            "verification_and_manifest_seconds": verification_duration,
            "total_seconds": perf_counter() - run_started,
        },
    )
    return V1RunResult(
        output_root=root,
        run_manifest=run_manifest,
        verification=final_report,
        geometry=geometry,
        tracks=tracks,
        decomposition=decomposition,
        completion=completion,
    )


def _commit_run(
    root: Path, run_manifest: RunManifest, stage_report: VerificationReport
) -> VerificationReport:
    json_contract_artifact(root, "run_manifest.json", run_manifest)
    atomic_write_json(
        root / "run_complete.json",
        {
            "schema_version": "cog4d_run_complete_v1",
            "status": "success",
            "run_manifest_sha256": sha256_file(root / "run_manifest.json"),
            "counts": run_manifest.counts.to_dict(),
        },
    )
    final_report = _verify_run_reusing_stage_report(
        root, verified_stage_report=stage_report
    )
    if not final_report.ok:
        raise RuntimeError(
            "Terminal artifact verification failed: " + "; ".join(final_report.errors)
        )
    return final_report


def commit_matching_shapes(
    foundation: V1RunResult, completion: CompletionManifest
) -> V1RunResult:
    """Keep the original completion, then bind the matching mesh to the run."""
    root = foundation.output_root
    original = foundation.completion
    restored = tuple(
        replace(new, mesh=old.mesh)
        for old, new in zip(original.objects, completion.objects, strict=True)
    )
    if replace(completion, objects=restored) != original:
        raise ValueError("shape selection changed the completion identities")
    json_contract_artifact(root, "initial_completion_manifest.json", original)
    (root / "run_complete.json").unlink()
    ref = json_contract_artifact(root, "completion_manifest.json", completion)
    stage = verify_stage_outputs(root, foundation.decomposition.manifest, completion)
    if not stage.ok:
        raise RuntimeError("Invalid selected completion: " + "; ".join(stage.errors))
    manifest = replace(
        foundation.run_manifest, completion_manifest=ref, verifier=stage.to_contract()
    )
    report = _commit_run(root, manifest, stage)
    return replace(
        foundation, completion=completion, verification=report, run_manifest=manifest
    )
