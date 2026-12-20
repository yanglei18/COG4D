"""Preflight and acceptance checks for bounded real-sample pilot runs."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

from PIL import Image

from cog4d.backends import BackendKind, create_backend, managed_backend
from cog4d.config import BackendConfig, config_hash
from cog4d.contracts import (
    BackendProvenance,
    CompletionManifest,
    CompletionStatus,
    FullRunManifest,
    FullSceneManifest,
    GeometryManifest,
    JsonContract,
    ObjectQueries,
    ObjectQuery,
    PairMatchPayload,
    QueryKind,
    RunManifest,
    SceneDecompositionManifest,
    SequenceManifest,
    TrackManifest,
    TrackStatus,
    json_sha256,
)
from cog4d.full_config import FullCog4DConfig, correspondence_config_hash
from cog4d.io.artifacts import load_json, safe_artifact_path, sha256_file
from cog4d.pipeline.v1 import backend_mapping
from cog4d.runtime.full_verify import verify_full_run
from cog4d.runtime.inputs import normalize_sequence_inputs
from cog4d.runtime.verify import VerificationReport

_HARD_MIN_FRAMES = 3
_RECOMMENDED_FRAME_RANGE = (10, 30)
_EXPECTED_REAL_BACKENDS: tuple[tuple[BackendKind, str], ...] = (
    ("geometry", "pi3x"),
    ("tracking", "sam3"),
    ("completion", "sam3d"),
    ("matching", "mast3r"),
)
_ContractT = TypeVar("_ContractT", bound=JsonContract)


@dataclass(frozen=True, slots=True)
class RealPilotPreflightReport:
    """Deterministic result of checks that run before backend inference."""

    status: str
    frame_count: int
    query_count: int
    timestamps_present: bool
    backend_names: tuple[tuple[str, str], ...]
    sequence_id: str
    sequence_manifest_sha256: str
    object_queries_sha256: str
    foundation_config_sha256: str
    correspondence_config_sha256: str
    grounding_config_sha256: str
    composition_config_sha256: str
    checked_backend_assets: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ready" and not self.errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BackendProvenanceSummary:
    """Pilot-level classification of one external backend boundary."""

    stage: str
    names: tuple[str, ...]
    mock: bool
    dirty: bool
    complete: bool
    provenances: tuple[BackendProvenance, ...]


@dataclass(frozen=True, slots=True)
class RealPilotClaims:
    """Claims permitted by this integration-only validation layer."""

    runtime_integration: bool
    artifact_closure: bool
    real_backend_execution: bool
    clean_source_reproduction: bool
    paper_exact: bool = False
    benchmark_validated: bool = False
    quantitative_metrics: bool = False


@dataclass(frozen=True, slots=True)
class RealPilotVerificationReport:
    """Independent pilot acceptance result with conservative claim flags."""

    status: str
    classification: str
    full_verification: VerificationReport
    frame_count: int
    query_count: int
    grounded_track_count: int
    query_to_selected_tracks: tuple[tuple[str, tuple[str, ...]], ...]
    grounded_observations_by_track: tuple[tuple[str, int], ...]
    backend_provenance: tuple[BackendProvenanceSummary, ...]
    claims: RealPilotClaims
    sequence_id: str | None = None
    sequence_manifest_sha256: str | None = None
    object_queries_sha256: str | None = None
    run_manifest_sha256: str | None = None
    full_run_manifest_sha256: str | None = None
    foundation_config_sha256: str | None = None
    correspondence_config_sha256: str | None = None
    grounding_config_sha256: str | None = None
    composition_config_sha256: str | None = None
    metrics: None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "verified" and not self.errors and not self.warnings

    @property
    def full_run_verification(self) -> VerificationReport:
        """Compatibility alias emphasizing that the nested verifier runs first."""

        return self.full_verification

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _configured_backends(
    config: FullCog4DConfig,
) -> tuple[tuple[BackendKind, BackendConfig], ...]:
    return (
        ("geometry", config.foundation.geometry),
        ("tracking", config.foundation.tracking),
        ("completion", config.foundation.completion),
        ("matching", config.matching),
    )


def _prompt_errors(sequence: SequenceManifest, queries: ObjectQueries) -> list[str]:
    errors: list[str] = []
    for query in queries.queries:
        frame = sequence.frame(query.seed_frame_id)
        if query.kind is QueryKind.TEXT:
            if query.payload.text is None or not query.payload.text.strip():
                errors.append(f"query {query.query_id} is missing prompt text")
        elif query.kind is QueryKind.BOX:
            box = query.payload.box_xyxy
            if box is None:
                errors.append(f"query {query.query_id} is missing box coordinates")
            elif not (
                0.0 <= box[0] < box[2] <= frame.width
                and 0.0 <= box[1] < box[3] <= frame.height
            ):
                errors.append(
                    f"query {query.query_id} box lies outside seed-frame bounds"
                )
        elif any(
            not (0.0 <= x < frame.width and 0.0 <= y < frame.height)
            for x, y in query.payload.points_xy
        ):
            errors.append(
                f"query {query.query_id} point lies outside seed-frame bounds"
            )
    return errors


def _query_coverage_error(query: ObjectQuery, selected_count: int) -> str | None:
    if query.kind is QueryKind.TEXT:
        if selected_count < 1:
            return f"text query {query.query_id} has no selected instance track"
        return None
    if selected_count != 1:
        return (
            f"query {query.query_id} must map to exactly one selected track; "
            f"found {selected_count}"
        )
    return None


def _timestamp_errors(
    sequence: SequenceManifest,
    *,
    require_timestamps: bool,
) -> tuple[bool, list[str], list[str]]:
    values = tuple(frame.timestamp for frame in sequence.frames)
    present = all(value is not None for value in values)
    absent = all(value is None for value in values)
    errors: list[str] = []
    warnings: list[str] = []
    if not present and not absent:
        errors.append("timestamps must be provided for all frames or none")
    elif present:
        timestamps = tuple(float(value) for value in values if value is not None)
        if any(
            right <= left
            for left, right in zip(timestamps, timestamps[1:], strict=False)
        ):
            errors.append("timestamps must be strictly increasing")
    elif require_timestamps:
        errors.append("timestamps are required for this pilot")
    else:
        warnings.append("timestamps are absent; manifest frame order is authoritative")
    return present, errors, warnings


def _image_metadata_errors(sequence: SequenceManifest) -> list[str]:
    errors: list[str] = []
    for frame in sequence.frames:
        path = Path(frame.rgb_path)
        try:
            with Image.open(path) as image:
                actual_size = image.size
                image.verify()
        except (OSError, ValueError) as error:
            errors.append(f"cannot decode RGB frame {frame.frame_id!r}: {error}")
            continue
        declared_size = (frame.width, frame.height)
        if actual_size != declared_size:
            errors.append(
                f"RGB frame {frame.frame_id!r} size mismatch: "
                f"manifest={declared_size}, image={actual_size}"
            )
    return errors


def _check_backend_assets(config: FullCog4DConfig) -> tuple[list[str], list[str]]:
    checked: list[str] = []
    errors: list[str] = []
    foundation_hash = config_hash(config.foundation)
    matching_hash = correspondence_config_hash(config)
    with tempfile.TemporaryDirectory(prefix="cog4d_pilot_assets_") as directory:
        artifact_root = Path(directory)
        for kind, backend_config in _configured_backends(config):
            semantic_hash = matching_hash if kind == "matching" else foundation_hash
            try:
                with managed_backend(
                    create_backend(
                        kind,
                        backend_config.name,
                        backend_mapping(
                            backend_config,
                            semantic_hash,
                            option_overrides={
                                "artifact_root": str(artifact_root),
                                "preload_model": False,
                            },
                        ),
                    )
                ):
                    pass
            except (OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
                errors.append(
                    f"{kind} backend asset check failed for "
                    f"{backend_config.name!r}: {error}"
                )
            else:
                checked.append(kind)
    return checked, errors


def preflight_real_pilot(
    *,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    config: FullCog4DConfig,
    run_root: Path,
    input_base_dir: Path | None = None,
    require_timestamps: bool = False,
    allow_mock: bool = False,
    check_backend_assets: bool = False,
) -> RealPilotPreflightReport:
    """Fail fast on inputs, policy, and optionally backend assets before inference."""

    errors: list[str] = []
    warnings: list[str] = []
    try:
        normalized = normalize_sequence_inputs(sequence, base_dir=input_base_dir)
    except (OSError, ValueError) as error:
        errors.append(str(error))
        normalized = sequence
    errors.extend(_image_metadata_errors(normalized))
    try:
        queries.validate_against(normalized)
        errors.extend(_prompt_errors(normalized, queries))
    except (KeyError, ValueError) as error:
        errors.append(f"invalid object queries: {error}")

    frame_count = len(normalized.frames)
    if frame_count < _HARD_MIN_FRAMES:
        errors.append(f"real pilots require at least {_HARD_MIN_FRAMES} frames")
    recommended_min, recommended_max = _RECOMMENDED_FRAME_RANGE
    if not recommended_min <= frame_count <= recommended_max:
        warnings.append(
            f"recommended real-pilot size is {recommended_min}-{recommended_max} frames"
        )
    timestamps_present, timestamp_errors, timestamp_warnings = _timestamp_errors(
        normalized,
        require_timestamps=require_timestamps,
    )
    errors.extend(timestamp_errors)
    warnings.extend(timestamp_warnings)

    root = run_root.expanduser().resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        errors.append(f"run root already exists and is nonempty: {root}")

    configured = _configured_backends(config)
    backend_names = tuple((kind, backend.name) for kind, backend in configured)
    expected = dict(_EXPECTED_REAL_BACKENDS)
    for kind, backend in configured:
        if backend.name != expected[kind] and not (
            allow_mock and "mock" in backend.name.lower()
        ):
            errors.append(
                f"{kind} backend must be {expected[kind]!r}; got {backend.name!r}"
            )
        if (
            kind == "tracking"
            and "mock" in backend.name.lower()
            and any(query.kind is not QueryKind.BOX for query in queries.queries)
        ):
            errors.append(
                f"tracking backend {backend.name!r} supports BOX queries only; "
                "use --box for synthetic smoke or SAM3 for text or point prompts"
            )

    pipeline = config.foundation.pipeline
    if pipeline.min_track_frames < _HARD_MIN_FRAMES:
        errors.append("pipeline.min_track_frames must be at least 3")
    if pipeline.min_consecutive_frames < _HARD_MIN_FRAMES:
        errors.append("pipeline.min_consecutive_frames must be at least 3")
    if pipeline.allow_partial_failures:
        errors.append("pipeline must not allow partial failures")
    if config.rendering.coarse_placement_source != "completion_reference":
        errors.append("rendering must use coarse_placement_source=completion_reference")
    if not config.composition.retain_observed_environment:
        errors.append("composition must retain the observed environment")
    if not config.composition.retain_complete_objects:
        errors.append("composition must retain complete objects")

    checked: list[str] = []
    if check_backend_assets:
        checked, asset_errors = _check_backend_assets(config)
        errors.extend(asset_errors)
    return RealPilotPreflightReport(
        status="ready" if not errors else "failed",
        frame_count=frame_count,
        query_count=len(queries.queries),
        timestamps_present=timestamps_present,
        backend_names=backend_names,
        sequence_id=normalized.sequence_id,
        sequence_manifest_sha256=json_sha256(normalized),
        object_queries_sha256=json_sha256(queries),
        foundation_config_sha256=config_hash(config.foundation),
        correspondence_config_sha256=correspondence_config_hash(config),
        grounding_config_sha256=config_hash(config.grounding),
        composition_config_sha256=config_hash(config.composition),
        checked_backend_assets=tuple(checked),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def preflight_binding_errors(
    report_path: Path,
    *,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    config: FullCog4DConfig,
    input_base_dir: Path,
    require_backend_assets: bool = True,
) -> list[str]:
    """Reopen a preflight report and bind it to the exact pending inference."""

    try:
        payload = load_json(report_path)
        normalized = normalize_sequence_inputs(sequence, base_dir=input_base_dir)
    except (OSError, TypeError, ValueError) as error:
        return [f"cannot validate preflight report binding: {error}"]
    errors: list[str] = []
    if payload.get("status") != "ready" or payload.get("errors") not in ([], ()):
        errors.append("preflight report is not ready")
    expected = {
        "sequence_id": normalized.sequence_id,
        "sequence_manifest_sha256": json_sha256(normalized),
        "object_queries_sha256": json_sha256(queries),
        "foundation_config_sha256": config_hash(config.foundation),
        "correspondence_config_sha256": correspondence_config_hash(config),
        "grounding_config_sha256": config_hash(config.grounding),
        "composition_config_sha256": config_hash(config.composition),
    }
    for name, value in expected.items():
        if payload.get(name) != value:
            errors.append(f"preflight report {name} does not match this run")
    if require_backend_assets:
        checked_assets = payload.get("checked_backend_assets")
        if not isinstance(checked_assets, list) or set(checked_assets) != {
            "geometry",
            "tracking",
            "completion",
            "matching",
        }:
            errors.append("preflight report does not verify all backend assets")
    return errors


def _read_contract(
    root: Path,
    relative_path: str,
    contract_type: type[_ContractT],
) -> _ContractT:
    return contract_type.read_json(safe_artifact_path(root, relative_path))


def _is_mock(provenance: BackendProvenance) -> bool:
    return "mock" in provenance.name.strip().lower()


def _is_complete_real_provenance(provenance: BackendProvenance) -> bool:
    return all(
        value is not None
        for value in (
            provenance.source_commit,
            provenance.checkpoint_sha256,
            provenance.config_hash,
        )
    )


def _summarize_provenance(
    stage: str,
    provenances: Iterable[BackendProvenance],
) -> BackendProvenanceSummary:
    values = tuple(provenances)
    return BackendProvenanceSummary(
        stage=stage,
        names=tuple(sorted({item.name for item in values})),
        mock=any(_is_mock(item) for item in values),
        dirty=any(
            item.source_dirty or any(source.dirty for source in item.auxiliary_sources)
            for item in values
        ),
        complete=bool(values)
        and all(
            _is_mock(item) or _is_complete_real_provenance(item) for item in values
        ),
        provenances=values,
    )


def _failed_verification_report(
    full_report: VerificationReport,
    errors: list[str],
    warnings: list[str],
) -> RealPilotVerificationReport:
    return RealPilotVerificationReport(
        status="failed",
        classification="invalid",
        full_verification=full_report,
        frame_count=0,
        query_count=0,
        grounded_track_count=0,
        query_to_selected_tracks=(),
        grounded_observations_by_track=(),
        backend_provenance=(),
        claims=RealPilotClaims(
            runtime_integration=False,
            artifact_closure=full_report.ok and not full_report.warnings,
            real_backend_execution=False,
            clean_source_reproduction=False,
        ),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def verify_real_pilot(
    run_root: Path,
    *,
    allow_mock: bool = False,
    min_grounded_observations: int = 3,
    scale_min: float = 0.05,
    scale_max: float = 20.0,
    _verified_full_report: VerificationReport | None = None,
) -> RealPilotVerificationReport:
    """Verify full closure, then enforce the real-pilot acceptance boundary."""

    full_report = (
        verify_full_run(run_root)
        if _verified_full_report is None
        else _verified_full_report
    )
    errors = list(full_report.errors)
    warnings = list(full_report.warnings)
    if full_report.status != "verified":
        return _failed_verification_report(full_report, errors, warnings)
    if full_report.warnings:
        errors.extend(
            f"full-run verifier warning is not allowed: {warning}"
            for warning in full_report.warnings
        )
    if min_grounded_observations < _HARD_MIN_FRAMES:
        raise ValueError("min_grounded_observations must be at least 3")
    if not (math.isfinite(scale_min) and math.isfinite(scale_max)):
        raise ValueError("scale bounds must be finite")
    if scale_min <= 0.0 or scale_max <= scale_min:
        raise ValueError("scale bounds must satisfy 0 < min < max")

    root = run_root.expanduser().resolve()
    try:
        foundation = RunManifest.read_json(root / "run_manifest.json")
        run_manifest_sha256 = sha256_file(root / "run_manifest.json")
        sequence = _read_contract(
            root, foundation.sequence_manifest.path, SequenceManifest
        )
        queries = _read_contract(
            root, foundation.object_queries_manifest.path, ObjectQueries
        )
        decomposition = _read_contract(
            root,
            foundation.decomposition_manifest.path,  # type: ignore[union-attr]
            SceneDecompositionManifest,
        )
        geometry = _read_contract(
            root, decomposition.geometry_manifest.path, GeometryManifest
        )
        tracks = _read_contract(root, decomposition.track_manifest.path, TrackManifest)
        completion = _read_contract(
            root,
            foundation.completion_manifest.path,  # type: ignore[union-attr]
            CompletionManifest,
        )
        full = FullRunManifest.read_json(root / "full_run_manifest.json")
        full_run_manifest_sha256 = sha256_file(root / "full_run_manifest.json")
        scene = _read_contract(root, full.full_scene_manifest.path, FullSceneManifest)
        matching = tuple(
            _read_contract(root, item.pair_match_payload.path, PairMatchPayload).backend
            for item in full.hypotheses
        )
    except (OSError, TypeError, ValueError) as error:
        errors.append(f"cannot inspect verified pilot manifests: {error}")
        return _failed_verification_report(full_report, errors, warnings)

    query_by_id = {query.query_id: query for query in queries.queries}
    query_ids = set(query_by_id)
    selected_tracks = tuple(
        item for item in tracks.tracks if item.status is TrackStatus.SELECTED
    )
    if any(item.query_id not in query_ids for item in tracks.tracks):
        errors.append("track manifest contains a track for an unknown query")
    completion_by_id = {item.track_id: item for item in completion.objects}
    grounded_by_id = {item.track_id: item for item in scene.tracks}
    query_to_selected_tracks = tuple(
        (
            query_id,
            tuple(
                item.track_uid for item in selected_tracks if item.query_id == query_id
            ),
        )
        for query_id in sorted(query_ids)
    )
    coverage_by_query = dict(query_to_selected_tracks)
    for query_id in sorted(query_ids):
        covered_uids = coverage_by_query[query_id]
        coverage_error = _query_coverage_error(query_by_id[query_id], len(covered_uids))
        if coverage_error is not None:
            errors.append(coverage_error)
            continue
        for track_uid in covered_uids:
            track = next(
                item for item in selected_tracks if item.track_uid == track_uid
            )
            completed = completion_by_id.get(track.track_id)
            if completed is None or completed.status is not CompletionStatus.SUCCESS:
                errors.append(f"selected track {track_uid} lacks successful completion")
            if track.track_id not in grounded_by_id:
                errors.append(f"selected track {track_uid} lacks grounding")
    failed_objects = tuple(
        item
        for item in completion.objects
        if item.status is not CompletionStatus.SUCCESS
    )
    if failed_objects:
        errors.append(f"completion contains {len(failed_objects)} failed object(s)")

    grounded_observations_by_track = tuple(
        (track.track_uid, len(track.trajectory.observations)) for track in scene.tracks
    )
    for grounded_track in scene.tracks:
        observation_count = len(grounded_track.trajectory.observations)
        if observation_count < min_grounded_observations:
            errors.append(
                f"grounded track {grounded_track.track_uid} has "
                f"{observation_count} observations; "
                f"requires at least {min_grounded_observations}"
            )
        if not scale_min <= grounded_track.shared_scale <= scale_max:
            errors.append(
                f"grounded track {grounded_track.track_uid} "
                f"scale {grounded_track.shared_scale} "
                f"lies outside bounds [{scale_min}, {scale_max}]"
            )
    if scene.observed_environment.point_count <= 0:
        errors.append("observed environment must contain at least one point")
    input_frames = {(item.frame_index, item.frame_id) for item in sequence.frames}
    scene_frames = {(item.frame_index, item.frame_id) for item in scene.frames}
    if scene_frames != input_frames:
        errors.append("full-scene states do not cover every input frame")

    summaries = (
        _summarize_provenance("geometry", (geometry.backend,)),
        _summarize_provenance("tracking", (tracks.backend,)),
        _summarize_provenance("completion", (completion.backend,)),
        _summarize_provenance("matching", matching),
    )
    if matching and any(item != matching[0] for item in matching[1:]):
        errors.append("matching provenance is inconsistent across hypotheses")
    expected: dict[str, str] = dict(_EXPECTED_REAL_BACKENDS)
    for summary in summaries:
        if summary.mock:
            if not allow_mock:
                errors.append(f"{summary.stage} provenance is mock: {summary.names}")
        elif summary.names != (expected[summary.stage],):
            errors.append(
                f"{summary.stage} provenance must be {expected[summary.stage]!r}; "
                f"got {summary.names}"
            )
        elif not summary.complete:
            errors.append(f"{summary.stage} real provenance is incomplete")

    any_mock = any(item.mock for item in summaries)
    any_dirty = any(item.dirty for item in summaries)
    status = "verified" if not errors and not warnings else "failed"
    classification = (
        "invalid"
        if status == "failed"
        else "synthetic_mock"
        if any_mock
        else "engineering_smoke"
        if any_dirty
        else "real_backend_pilot"
    )
    artifact_closure = full_report.ok and not full_report.warnings
    real_execution = status == "verified" and not any_mock
    return RealPilotVerificationReport(
        status=status,
        classification=classification,
        full_verification=full_report,
        frame_count=len(sequence.frames),
        query_count=len(queries.queries),
        grounded_track_count=len(scene.tracks),
        query_to_selected_tracks=query_to_selected_tracks,
        grounded_observations_by_track=grounded_observations_by_track,
        backend_provenance=summaries,
        claims=RealPilotClaims(
            runtime_integration=status == "verified",
            artifact_closure=artifact_closure,
            real_backend_execution=real_execution,
            # SAM3D loads transitive checkpoints from its YAML.  Until those
            # assets have an independently verified manifest, this stronger
            # claim must remain false even when declared sources are clean.
            clean_source_reproduction=False,
        ),
        sequence_id=sequence.sequence_id,
        sequence_manifest_sha256=foundation.input_manifest_sha256,
        object_queries_sha256=foundation.object_queries_sha256,
        run_manifest_sha256=run_manifest_sha256,
        full_run_manifest_sha256=full_run_manifest_sha256,
        foundation_config_sha256=full.foundation_config_hash,
        correspondence_config_sha256=full.correspondence_config_hash,
        grounding_config_sha256=full.grounding_config_hash,
        composition_config_sha256=full.composition_config_hash,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
