"""Cross-artifact closure checks for correspondence debug inputs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypeVar

import numpy as np

from cog4d.contracts import (
    CompletionManifest,
    CompletionStatus,
    CorrespondenceHypothesis,
    FileArtifact,
    GeometryManifest,
    GroundedTrack,
    GroundingArtifactRecord,
    HypothesisArtifactRecord,
    JsonContract,
    ObjectQueries,
    ObservationStatus,
    PairMatchPayload,
    RunManifest,
    SceneDecompositionManifest,
    SequenceManifest,
    TrackManifest,
    TrackStatus,
    json_sha256,
)
from cog4d.io.artifacts import load_json
from cog4d.visualization.artifacts import (
    ArtifactLoader,
    VisualizationSourceError,
)

ContractT = TypeVar("ContractT", bound=JsonContract)


def validate_foundation(
    *,
    run: RunManifest,
    sequence: SequenceManifest,
    queries: ObjectQueries,
    decomposition: SceneDecompositionManifest,
    geometry: GeometryManifest,
    tracks: TrackManifest,
    completion: CompletionManifest | None = None,
) -> None:
    """Close the foundation manifest graph before rendering any frame."""

    if sequence.sequence_id != run.sequence_id:
        raise VisualizationSourceError("sequence and run identities disagree")
    if json_sha256(sequence) != run.input_manifest_sha256:
        raise VisualizationSourceError("sequence canonical digest disagrees with run")
    if json_sha256(queries) != run.object_queries_sha256:
        raise VisualizationSourceError("query canonical digest disagrees with run")
    try:
        queries.validate_against(sequence)
    except ValueError as error:
        raise VisualizationSourceError(
            f"object queries are invalid: {error}"
        ) from error
    for name, manifest in (
        ("decomposition", decomposition),
        ("geometry", geometry),
        ("tracks", tracks),
    ):
        if manifest.sequence_id != run.sequence_id:
            raise VisualizationSourceError(f"{name} sequence identity disagrees")
        if manifest.config_hash != run.config_hash:
            raise VisualizationSourceError(f"{name} configuration disagrees")
        if manifest.input_manifest_sha256 != run.input_manifest_sha256:
            raise VisualizationSourceError(f"{name} input provenance disagrees")
    sequence_frames = tuple(
        (item.frame_index, item.frame_id) for item in sequence.frames
    )
    decomposition_frames = tuple(
        (item.frame_index, item.frame_id) for item in decomposition.frames
    )
    geometry_frames = tuple(
        (item.frame_index, item.frame_id) for item in geometry.frames
    )
    if decomposition_frames != sequence_frames or geometry_frames != sequence_frames:
        raise VisualizationSourceError("foundation frame order disagrees with sequence")
    track_identities = tuple((item.track_id, item.track_uid) for item in tracks.tracks)
    decomposition_tracks = tuple(
        (item.track_id, item.track_uid) for item in decomposition.tracks
    )
    if decomposition_tracks != track_identities:
        raise VisualizationSourceError("decomposition and track identities disagree")
    query_by_id = {item.query_id: item for item in queries.queries}
    frame_set = set(sequence_frames)
    for track in tracks.tracks:
        query = query_by_id.get(track.query_id)
        if query is None or query.camera_id != track.camera_id:
            raise VisualizationSourceError(
                f"track {track.track_uid} does not map to an input query"
            )
        if any(
            (item.frame_index, item.frame_id) not in frame_set
            for item in track.observations
        ):
            raise VisualizationSourceError(
                f"track {track.track_uid} references an unknown frame"
            )
    if completion is None:
        return
    if (
        completion.sequence_id != run.sequence_id
        or completion.config_hash != run.config_hash
        or completion.input_manifest_sha256 != run.input_manifest_sha256
    ):
        raise VisualizationSourceError(
            "completion and foundation manifests disagree on provenance"
        )
    selected = {
        item.track_id for item in tracks.tracks if item.status is TrackStatus.SELECTED
    }
    if set(completion.selected_track_ids) != selected:
        raise VisualizationSourceError(
            "completion selection differs from selected track records"
        )
    tracks_by_id = {item.track_id: item for item in tracks.tracks}
    for completed in completion.objects:
        completed_track = tracks_by_id.get(completed.track_id)
        if completed_track is None or completed_track.track_uid != completed.track_uid:
            raise VisualizationSourceError(
                "completion object identity differs from track manifest"
            )
        if (
            completed.status is CompletionStatus.SUCCESS
            and completed.actual_reference_frame
            not in {item.frame_id for item in completed_track.observations}
        ):
            raise VisualizationSourceError(
                f"completion reference is absent from track {completed.track_uid}"
            )


def mapping_records(
    path: Path,
    *,
    expected_schema: str,
    key: str,
    record_type: type[ContractT],
) -> tuple[str, str, tuple[ContractT, ...]]:
    """Decode a partial-stage manifest while retaining sequence/config closure."""

    try:
        payload = load_json(path)
    except (OSError, TypeError, ValueError) as error:
        raise VisualizationSourceError(f"invalid {path.name}: {error}") from error
    if payload.get("schema_version") != expected_schema:
        raise VisualizationSourceError(f"unsupported schema in {path.name}")
    sequence_id = payload.get("sequence_id")
    config_hash = payload.get("config_hash")
    if not isinstance(sequence_id, str) or not sequence_id:
        raise VisualizationSourceError(f"{path.name} has no sequence_id")
    if (
        not isinstance(config_hash, str)
        or len(config_hash) != 64
        or any(char not in "0123456789abcdef" for char in config_hash.lower())
    ):
        raise VisualizationSourceError(f"{path.name} has an invalid config_hash")
    raw_records = payload.get(key)
    if not isinstance(raw_records, list):
        raise VisualizationSourceError(f"{path.name} has no {key} array")
    try:
        records: list[ContractT] = []
        for item in raw_records:
            if not isinstance(item, Mapping):
                raise TypeError("record must be a JSON object")
            records.append(record_type.from_dict(item))
        return sequence_id, config_hash.lower(), tuple(records)
    except (TypeError, ValueError) as error:
        raise VisualizationSourceError(
            f"invalid records in {path.name}: {error}"
        ) from error


def authoritative_manifest(
    loader: ArtifactLoader,
    artifact: FileArtifact,
    expected_name: str,
) -> Path:
    """Resolve a full-run root manifest and reject aliases or path escapes."""

    if artifact.path != expected_name:
        raise VisualizationSourceError(
            f"full run {expected_name} reference is not authoritative: {artifact.path}"
        )
    expected = loader.root_file(expected_name)
    path = loader.path(artifact)
    if path != expected:
        raise VisualizationSourceError(
            f"full run {expected_name} reference is not authoritative: {artifact.path}"
        )
    return path


def validate_hypotheses(
    *,
    loader: ArtifactLoader,
    sequence: SequenceManifest,
    tracks: TrackManifest,
    records: tuple[HypothesisArtifactRecord, ...],
    config_hash: str,
) -> dict[str, tuple[HypothesisArtifactRecord, CorrespondenceHypothesis]]:
    """Verify pair, lifted hypothesis, identity, provenance, and array linkage."""

    frames = {(item.frame_id, item.frame_index) for item in sequence.frames}
    tracks_by_uid = {item.track_uid: item for item in tracks.tracks}
    accepted_by_uid = {
        item.track_uid: tuple(
            (observation.frame_index, observation.frame_id)
            for observation in item.observations
            if observation.status is ObservationStatus.ACCEPTED
        )
        for item in tracks.tracks
    }
    last_frame_rank: dict[str, int] = {}
    loaded: dict[str, tuple[HypothesisArtifactRecord, CorrespondenceHypothesis]] = {}
    identities: set[tuple[str, str, int, int]] = set()
    for record in records:
        label = f"{record.track_uid}/{record.frame_id}/{record.candidate_index}"
        pair = loader.contract(record.pair_match_payload, PairMatchPayload)
        hypothesis = loader.contract(
            record.correspondence_hypothesis,
            CorrespondenceHypothesis,
        )
        pair_digest = json_sha256(pair)
        hypothesis_digest = json_sha256(hypothesis)
        if pair_digest != record.pair_match_payload_sha256:
            raise VisualizationSourceError(
                f"pair-match canonical digest mismatch for {label}"
            )
        if hypothesis_digest != record.hypothesis_sha256:
            raise VisualizationSourceError(
                f"hypothesis canonical digest mismatch for {label}"
            )
        if hypothesis.pair_match_payload_sha256 != pair_digest:
            raise VisualizationSourceError(
                f"hypothesis references a different pair match for {label}"
            )
        identity = (
            record.sequence_id,
            record.track_uid,
            record.frame_index,
            record.candidate_index,
        )
        pair_identity = (
            pair.request.sequence_id,
            pair.request.track_uid,
            pair.request.frame_index,
            pair.request.candidate_index,
        )
        hypothesis_identity = (
            hypothesis.sequence_id,
            hypothesis.track_uid,
            hypothesis.frame_index,
            hypothesis.candidate_index,
        )
        if identity != pair_identity or identity != hypothesis_identity:
            raise VisualizationSourceError(
                f"correspondence identity mismatch for {label}"
            )
        if (
            pair.request.frame_id != record.frame_id
            or hypothesis.frame_id != record.frame_id
        ):
            raise VisualizationSourceError(
                f"correspondence frame ID mismatch for {label}"
            )
        if record.sequence_id != sequence.sequence_id:
            raise VisualizationSourceError(
                f"correspondence sequence mismatch for {label}"
            )
        if (record.frame_id, record.frame_index) not in frames:
            raise VisualizationSourceError(f"unknown correspondence frame for {label}")
        persisted_track = tracks_by_uid.get(record.track_uid)
        if persisted_track is None or persisted_track.track_id != record.track_id:
            raise VisualizationSourceError(f"correspondence track mismatch for {label}")
        accepted = accepted_by_uid[record.track_uid]
        accepted_key = (record.frame_index, record.frame_id)
        if accepted_key not in accepted:
            raise VisualizationSourceError(
                f"correspondence frame is not an accepted observation for {label}"
            )
        frame_rank = accepted.index(accepted_key)
        if frame_rank < last_frame_rank.get(record.track_uid, -1):
            raise VisualizationSourceError(
                "correspondence frames are not in accepted order for "
                f"{record.track_uid}"
            )
        last_frame_rank[record.track_uid] = frame_rank
        if pair.backend != hypothesis.backend:
            raise VisualizationSourceError(
                f"matcher/lifter provenance mismatch for {label}"
            )
        if pair.backend.config_hash != config_hash:
            raise VisualizationSourceError(
                f"correspondence config mismatch for {label}"
            )
        if identity in identities or hypothesis_digest in loaded:
            raise VisualizationSourceError(
                f"duplicate correspondence hypothesis: {label}"
            )
        identities.add(identity)

        point_index = loader.array(record.rendering_point_index)
        expected_shape = tuple(
            reversed(pair.request.rendering_grid.processed_resolution)
        )
        if point_index.shape != expected_shape:
            raise VisualizationSourceError(
                f"rendering point-index grid mismatch for {label}"
            )
        if not np.issubdtype(point_index.dtype, np.integer):
            raise VisualizationSourceError(
                f"rendering point-index grid is not integral for {label}"
            )
        point_index_values = np.asarray(point_index, dtype=np.int64)
        if np.any(point_index_values < -1):
            raise VisualizationSourceError(
                f"rendering point-index grid has an invalid sentinel for {label}"
            )
        loader.path(pair.request.observation_image)
        loader.path(pair.request.rendering_image)
        if pair.request.observation_mask is not None:
            loader.array(pair.request.observation_mask)
        if pair.request.rendering_validity is not None:
            validity = loader.array(pair.request.rendering_validity)
            if validity.ndim == 3:
                validity = validity[..., 0]
            if validity.shape != expected_shape or not np.array_equal(
                validity.astype(np.bool_), point_index_values >= 0
            ):
                raise VisualizationSourceError(
                    f"rendering validity and point-index grid disagree for {label}"
                )
        canonical_points = loader.array(hypothesis.canonical_points)
        scene_points = loader.array(hypothesis.scene_points)
        weights = loader.array(hypothesis.weights)
        for name, values in (
            ("canonical points", canonical_points),
            ("scene points", scene_points),
            ("weights", weights),
        ):
            if not np.issubdtype(values.dtype, np.floating) or not np.all(
                np.isfinite(values)
            ):
                raise VisualizationSourceError(
                    f"{name} contain invalid numeric values for {label}"
                )
        weight_values = np.asarray(weights, dtype=np.float64)
        if np.any((weight_values < 0.0) | (weight_values > 1.0)):
            raise VisualizationSourceError(
                f"correspondence weights lie outside [0, 1] for {label}"
            )
        persisted_mean = float(np.mean(weight_values, dtype=np.float64))
        if not np.isclose(
            persisted_mean,
            hypothesis.mean_confidence,
            rtol=1.0e-6,
            atol=1.0e-7,
        ):
            raise VisualizationSourceError(
                f"correspondence mean confidence mismatch for {label}"
            )
        for endpoint_artifact in (
            record.observation_source_pixels,
            record.rendering_pixels,
        ):
            if endpoint_artifact is not None:
                endpoints = loader.array(endpoint_artifact)
                if endpoints.shape[0] != hypothesis.support_count:
                    raise VisualizationSourceError(
                        f"lifted endpoint support mismatch for {label}"
                    )
                if not np.issubdtype(
                    endpoints.dtype, np.floating
                ) or not np.all(np.isfinite(endpoints)):
                    raise VisualizationSourceError(
                        f"lifted endpoints contain invalid values for {label}"
                    )
        loaded[hypothesis_digest] = (record, hypothesis)
    return loaded


def accepted_hypothesis_records(
    *,
    tracks: TrackManifest,
    records: tuple[HypothesisArtifactRecord, ...],
) -> tuple[tuple[HypothesisArtifactRecord, ...], int]:
    """Exclude legacy hypotheses produced outside the persisted track domain."""

    accepted_by_uid = {
        item.track_uid: {
            (observation.frame_index, observation.frame_id)
            for observation in item.observations
            if observation.status is ObservationStatus.ACCEPTED
        }
        for item in tracks.tracks
    }
    retained = tuple(
        record
        for record in records
        if (record.frame_index, record.frame_id)
        in accepted_by_uid.get(record.track_uid, set())
    )
    return retained, len(records) - len(retained)


def validate_grounding(
    *,
    loader: ArtifactLoader,
    sequence: SequenceManifest,
    tracks: TrackManifest,
    records: tuple[GroundingArtifactRecord, ...],
    hypotheses: dict[str, tuple[HypothesisArtifactRecord, CorrespondenceHypothesis]],
    config_hash: str,
) -> tuple[GroundedTrack, ...]:
    """Verify optional grounded selections against canonical hypotheses."""

    sequence_id = sequence.sequence_id
    tracks_by_uid = {item.track_uid: item for item in tracks.tracks}
    grounded: list[GroundedTrack] = []
    seen_tracks: set[tuple[int, str]] = set()
    for record in records:
        track = loader.contract(record.grounded_track, GroundedTrack)
        digest = json_sha256(track)
        identity = (record.track_id, record.track_uid)
        if digest != record.grounded_track_sha256:
            raise VisualizationSourceError(
                f"grounded-track canonical digest mismatch for {record.track_uid}"
            )
        if (
            record.sequence_id != sequence_id
            or track.sequence_id != sequence_id
            or (track.track_id, track.track_uid) != identity
            or tracks_by_uid.get(record.track_uid) is None
            or tracks_by_uid[record.track_uid].track_id != record.track_id
        ):
            raise VisualizationSourceError(
                f"grounded-track identity mismatch for {record.track_uid}"
            )
        if track.grounding_config_hash != config_hash:
            raise VisualizationSourceError(
                f"grounding config mismatch for {record.track_uid}"
            )
        persisted_track = tracks_by_uid[record.track_uid]
        accepted_frames = tuple(
            (item.frame_index, item.frame_id)
            for item in persisted_track.observations
            if item.status is ObservationStatus.ACCEPTED
        )
        grounded_frames = tuple(
            (item.frame_index, item.frame_id)
            for item in track.trajectory.observations
        )
        grounded_set = set(grounded_frames)
        expected_order = tuple(
            item for item in accepted_frames if item in grounded_set
        )
        if (
            not grounded_set.issubset(accepted_frames)
            or grounded_frames != expected_order
        ):
            raise VisualizationSourceError(
                "grounded trajectory is not an ordered subset of accepted "
                f"observations for {record.track_uid}"
            )
        selected = tuple(
            item.hypothesis_sha256 for item in track.trajectory.observations
        )
        if selected != record.selected_hypothesis_sha256s:
            raise VisualizationSourceError(
                f"grounding selection mismatch for {record.track_uid}"
            )
        for observation in track.trajectory.observations:
            linked = hypotheses.get(observation.hypothesis_sha256)
            if linked is None:
                raise VisualizationSourceError(
                    f"grounding selects an unknown hypothesis for {record.track_uid}"
                )
            hypothesis_record, hypothesis = linked
            expected = (
                record.track_id,
                record.track_uid,
                observation.frame_id,
                observation.frame_index,
                observation.selected_candidate_index,
            )
            actual = (
                hypothesis_record.track_id,
                hypothesis_record.track_uid,
                hypothesis.frame_id,
                hypothesis.frame_index,
                hypothesis.candidate_index,
            )
            if (
                actual != expected
                or observation.support_count != hypothesis.support_count
            ):
                raise VisualizationSourceError(
                    f"grounding/correspondence linkage mismatch for {record.track_uid}"
                )
        if identity in seen_tracks:
            raise VisualizationSourceError(
                f"duplicate grounded-track identity: {record.track_uid}"
            )
        seen_tracks.add(identity)
        grounded.append(track)
    return tuple(grounded)
