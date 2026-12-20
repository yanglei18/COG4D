"""Standalone integrity checks for typed COG4D run artifacts."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

from cog4d.contracts import (
    ArrayArtifact,
    CompletionManifest,
    CompletionStatus,
    FileArtifact,
    GeometryManifest,
    ObjectQueries,
    PointCloudArtifact,
    RunManifest,
    SceneDecompositionManifest,
    SequenceManifest,
    TrackManifest,
    TrackStatus,
    VerifierResult,
    json_sha256,
)
from cog4d.io.artifacts import load_json, sha256_file
from cog4d.io.mesh import read_ply_counts
from cog4d.runtime.inputs import normalize_sequence_inputs

Artifact = FileArtifact | ArrayArtifact | PointCloudArtifact
MAX_ARTIFACT_HASH_WORKERS = 4


@dataclass(frozen=True)
class VerificationReport:
    status: str
    checked_artifacts: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "verified" and not self.errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_contract(self) -> VerifierResult:
        return VerifierResult(
            success=self.ok,
            checked_artifacts=self.checked_artifacts,
            errors=self.errors,
        )


def _safe_path(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    candidate = (resolved_root / relative_path).resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        raise ValueError(f"Artifact escapes run root: {relative_path}")
    return candidate


def _walk_artifacts(value: Any) -> Iterable[Artifact]:
    if isinstance(value, FileArtifact | ArrayArtifact | PointCloudArtifact):
        yield value
        return
    if is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            yield from _walk_artifacts(getattr(value, item.name))
    elif isinstance(value, tuple | list):
        for item in value:
            yield from _walk_artifacts(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_artifacts(item)


def _verify_artifacts(root: Path, values: Iterable[Any]) -> tuple[int, list[str]]:
    errors: list[str] = []
    checked_paths: set[str] = set()
    pending: list[tuple[Artifact, Path]] = []
    for value in values:
        for artifact in _walk_artifacts(value):
            if artifact.path in checked_paths:
                continue
            checked_paths.add(artifact.path)
            try:
                path = _safe_path(root, artifact.path)
            except ValueError as error:
                errors.append(str(error))
                continue
            if not path.is_file():
                errors.append(f"missing artifact: {artifact.path}")
                continue
            pending.append((artifact, path))

    def inspect(item: tuple[Artifact, Path]) -> tuple[str, int]:
        _, path = item
        return sha256_file(path), path.stat().st_size

    if len(pending) <= 1:
        inspected = tuple(inspect(item) for item in pending)
    else:
        with ThreadPoolExecutor(
            max_workers=min(MAX_ARTIFACT_HASH_WORKERS, len(pending)),
            thread_name_prefix="cog4d-artifact-hash",
        ) as executor:
            futures = tuple(executor.submit(inspect, item) for item in pending)
            # Consume in manifest order so diagnostic ordering stays deterministic.
            inspected = tuple(future.result() for future in futures)

    for (artifact, _), (digest, byte_count) in zip(
        pending,
        inspected,
        strict=True,
    ):
        if digest != artifact.sha256:
            errors.append(f"artifact hash mismatch: {artifact.path}")
        if isinstance(artifact, FileArtifact) and artifact.byte_count is not None:
            if byte_count != artifact.byte_count:
                errors.append(f"artifact byte count mismatch: {artifact.path}")
    return len(checked_paths), errors


def _stage_graph_errors(
    scene: SceneDecompositionManifest,
    completion: CompletionManifest,
    geometry: GeometryManifest,
    tracks: TrackManifest,
) -> list[str]:
    """Validate identities and provenance across the nested stage graph."""

    errors: list[str] = []
    manifests = (completion, geometry, tracks)
    if any(item.sequence_id != scene.sequence_id for item in manifests):
        errors.append("nested manifests target different sequences")
    if any(item.config_hash != scene.config_hash for item in manifests):
        errors.append("nested manifests use different configurations")
    if any(
        item.input_manifest_sha256 != scene.input_manifest_sha256 for item in manifests
    ):
        errors.append("nested manifests reference different sequence inputs")

    scene_frames = tuple((item.frame_index, item.frame_id) for item in scene.frames)
    geometry_frames = tuple(
        (item.frame_index, item.frame_id) for item in geometry.frames
    )
    if scene_frames != geometry_frames:
        errors.append("scene partitions and geometry frames do not match")

    scene_tracks = tuple((item.track_id, item.track_uid) for item in scene.tracks)
    manifest_tracks = tuple((item.track_id, item.track_uid) for item in tracks.tracks)
    if scene_tracks != manifest_tracks:
        errors.append("scene artifacts and track manifest identities do not match")

    selected = {
        item.track_id for item in tracks.tracks if item.status is TrackStatus.SELECTED
    }
    if set(completion.selected_track_ids) != selected:
        errors.append("completion selection differs from selected track records")
    tracks_by_id = {item.track_id: item for item in tracks.tracks}
    for obj in completion.objects:
        track = tracks_by_id.get(obj.track_id)
        if track is None or track.track_uid != obj.track_uid:
            errors.append("completion object identity differs from track manifest")
            continue
        frame_ids = {item.frame_id for item in track.observations}
        if (
            obj.status is CompletionStatus.SUCCESS
            and obj.actual_reference_frame not in frame_ids
        ):
            errors.append(f"completion reference is absent from track {obj.track_uid}")
    return errors


def verify_stage_outputs(
    root: Path,
    scene: SceneDecompositionManifest,
    completion: CompletionManifest,
) -> VerificationReport:
    """Verify stage manifests before committing the terminal run manifest."""

    errors: list[str] = []
    try:
        geometry_path = _safe_path(root, scene.geometry_manifest.path)
        tracks_path = _safe_path(root, scene.track_manifest.path)
        geometry = GeometryManifest.read_json(geometry_path)
        tracks = TrackManifest.read_json(tracks_path)
    except (OSError, TypeError, ValueError) as error:
        return VerificationReport("failed", 0, (f"invalid nested manifest: {error}",))
    errors.extend(_stage_graph_errors(scene, completion, geometry, tracks))
    checked, artifact_errors = _verify_artifacts(
        root,
        (scene, completion, geometry, tracks),
    )
    errors.extend(artifact_errors)

    for obj in completion.objects:
        if obj.status is not CompletionStatus.SUCCESS or obj.mesh is None:
            continue
        try:
            mesh_path = _safe_path(root, obj.mesh.artifact.path)
            vertices, faces = read_ply_counts(mesh_path)
        except (OSError, ValueError) as error:
            errors.append(f"invalid mesh for {obj.track_uid}: {error}")
            continue
        if vertices != obj.mesh.vertex_count or faces != obj.mesh.face_count:
            errors.append(f"mesh header count mismatch: {obj.track_uid}")

    status = "verified" if not errors else "failed"
    return VerificationReport(status, checked, tuple(errors))


def _verify_run_impl(
    run_root: Path,
    *,
    require_complete: bool,
    verified_stage_report: VerificationReport | None = None,
) -> VerificationReport:
    """Verify typed manifests, hashes, mesh headers, counts, and terminal marker."""

    root = run_root.resolve()
    run_path = root / "run_manifest.json"
    if not run_path.is_file():
        return VerificationReport("failed", 0, ("missing run_manifest.json",))
    try:
        run = RunManifest.read_json(run_path)
        if run.decomposition_manifest is None or run.completion_manifest is None:
            raise ValueError("run manifest has no stage references")
        scene = SceneDecompositionManifest.read_json(
            _safe_path(root, run.decomposition_manifest.path)
        )
        completion = CompletionManifest.read_json(
            _safe_path(root, run.completion_manifest.path)
        )
    except (OSError, TypeError, ValueError) as error:
        return VerificationReport(
            "failed", 0, (f"invalid run manifest graph: {error}",)
        )

    errors: list[str] = []
    input_checked = 0
    try:
        sequence = SequenceManifest.read_json(
            _safe_path(root, run.sequence_manifest.path)
        )
        queries = ObjectQueries.read_json(
            _safe_path(root, run.object_queries_manifest.path)
        )
        if sequence.sequence_id != run.sequence_id:
            raise ValueError("input sequence ID differs from the run manifest")
        if json_sha256(sequence) != run.input_manifest_sha256:
            raise ValueError("input sequence manifest hash mismatch")
        if json_sha256(queries) != run.object_queries_sha256:
            raise ValueError("object-query manifest hash mismatch")
        queries.validate_against(sequence)
        persisted_tracks = TrackManifest.read_json(
            _safe_path(root, scene.track_manifest.path)
        )
        sequence_frames = tuple(
            (item.frame_index, item.frame_id) for item in sequence.frames
        )
        scene_frames = tuple((item.frame_index, item.frame_id) for item in scene.frames)
        if scene_frames != sequence_frames:
            raise ValueError("scene frame order differs from the input sequence")
        queries_by_id = {item.query_id: item for item in queries.queries}
        for track in persisted_tracks.tracks:
            query = queries_by_id.get(track.query_id)
            if query is None or query.camera_id != track.camera_id:
                raise ValueError(
                    f"track {track.track_uid} does not map to an input object query"
                )
            observation_frames = tuple(
                (item.frame_index, item.frame_id) for item in track.observations
            )
            if any(item not in sequence_frames for item in observation_frames):
                raise ValueError(
                    f"track {track.track_uid} references a frame outside the sequence"
                )
        normalized = normalize_sequence_inputs(sequence, base_dir=root)
        input_checked = len(normalized.frames)
    except (OSError, TypeError, ValueError) as error:
        errors.append(f"invalid sequence inputs: {error}")

    if (
        run.sequence_id != scene.sequence_id
        or run.sequence_id != completion.sequence_id
    ):
        errors.append("run and stage manifests target different sequences")
    if (
        run.config_hash != scene.config_hash
        or run.config_hash != completion.config_hash
    ):
        errors.append("run and stage manifests use different configurations")
    if (
        run.input_manifest_sha256 != scene.input_manifest_sha256
        or run.input_manifest_sha256 != completion.input_manifest_sha256
    ):
        errors.append("run and stage manifests reference different sequence inputs")

    # ``run_v1`` has just verified these immutable stage artifacts before
    # committing the terminal manifest. Reuse that report in the same process
    # instead of hashing multi-gigabyte pointmaps a second time. Standalone
    # verification keeps the default and always reads every artifact afresh.
    stage_report = verified_stage_report or verify_stage_outputs(
        root,
        scene,
        completion,
    )
    errors.extend(stage_report.errors)
    run_checked, run_artifact_errors = _verify_artifacts(root, (run,))
    errors.extend(run_artifact_errors)
    checked = stage_report.checked_artifacts + run_checked + input_checked
    successes = sum(
        item.status is CompletionStatus.SUCCESS for item in completion.objects
    )
    failures = len(completion.objects) - successes
    expected_counts = (
        len(scene.frames),
        len(scene.tracks),
        len(completion.selected_track_ids),
        successes,
        failures,
    )
    actual_counts = (
        run.counts.frames,
        run.counts.tracks,
        run.counts.selected,
        run.counts.completion_successes,
        run.counts.completion_failures,
    )
    if actual_counts != expected_counts:
        errors.append("run counts do not match stage manifests")

    marker_path = root / "run_complete.json"
    warnings: list[str] = []
    if require_complete:
        if not marker_path.is_file():
            errors.append("missing run_complete.json")
        else:
            try:
                marker = load_json(marker_path)
                if marker.get("schema_version") != "cog4d_run_complete_v1":
                    errors.append("unsupported run_complete schema")
                if marker.get("status") != "success":
                    errors.append("run_complete status is not success")
                if marker.get("run_manifest_sha256") != sha256_file(run_path):
                    errors.append("run_complete references a different run manifest")
                if marker.get("counts") != run.counts.to_dict():
                    errors.append("run_complete counts differ from run manifest")
            except (OSError, ValueError) as error:
                errors.append(f"invalid run_complete marker: {error}")
    elif not marker_path.exists():
        warnings.append("terminal marker not written yet")

    status = "verified" if not errors else "failed"
    return VerificationReport(status, checked, tuple(errors), tuple(warnings))


def verify_run(run_root: Path, *, require_complete: bool = True) -> VerificationReport:
    """Independently verify a run, including every persisted stage artifact."""

    return _verify_run_impl(
        run_root,
        require_complete=require_complete,
    )


def _verify_run_reusing_stage_report(
    run_root: Path,
    *,
    verified_stage_report: VerificationReport,
    require_complete: bool = True,
) -> VerificationReport:
    """Close a terminal graph after its current stage graph was just verified."""

    return _verify_run_impl(
        run_root,
        require_complete=require_complete,
        verified_stage_report=verified_stage_report,
    )
