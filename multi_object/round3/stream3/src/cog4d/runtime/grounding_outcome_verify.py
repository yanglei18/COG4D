"""Cross-stage closure checks for versioned grounding outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path

from cog4d.config import config_hash
from cog4d.contracts import (
    CanonicalObjectRecord,
    CorrespondenceHypothesis,
    FullRunManifest,
    GroundedTrack,
    HypothesisArtifactRecord,
    ObservationStatus,
    TrackManifest,
)
from cog4d.contracts.full_run import GROUNDING_OUTCOMES_SCHEMA_VERSION
from cog4d.contracts.grounding_outcome import GroundingTrackOutcome
from cog4d.full_config import GroundingConfig
from cog4d.io.artifacts import load_json, safe_artifact_path


def read_grounding_outcomes(
    payload: Mapping[str, object],
) -> tuple[GroundingTrackOutcome, ...] | None:
    """Keep the legacy envelope byte-for-byte compatible; decode v3 strictly."""

    if payload.get("schema_version") != GROUNDING_OUTCOMES_SCHEMA_VERSION:
        return None
    records = payload.get("outcomes")
    if not isinstance(records, list) or any(
        not isinstance(item, dict) for item in records
    ):
        raise ValueError("grounding outcomes must be a list of outcome records")
    return tuple(GroundingTrackOutcome.from_dict(item) for item in records)


def grounding_outcome_errors(
    root: Path,
    manifest: FullRunManifest,
    completed: dict[int, CanonicalObjectRecord],
    persisted: TrackManifest,
    grounded: dict[int, GroundedTrack],
    hypotheses: tuple[tuple[HypothesisArtifactRecord, CorrespondenceHypothesis], ...],
) -> list[str]:
    try:
        payload = load_json(safe_artifact_path(root, manifest.grounding_manifest.path))
        outcomes = read_grounding_outcomes(payload)
        config = read_grounding_config(payload, manifest.grounding_config_hash)
    except (OSError, TypeError, ValueError) as error:
        return [f"invalid grounding outcomes: {error}"]
    if outcomes is None:
        return []
    if config is None:
        return ["grounding outcomes are missing their configuration snapshot"]
    errors: list[str] = []
    identities = {(item.track_id, item.track_uid) for item in outcomes}
    expected = {(item.track_id, item.track_uid) for item in completed.values()}
    if identities != expected or len(outcomes) != len(expected):
        errors.append(
            "grounding outcomes do not cover every successful mesh completion "
            "exactly once"
        )
    source_tracks = {item.track_id: item for item in persisted.tracks}
    for outcome in outcomes:
        track = grounded.get(outcome.track_id)
        if outcome.status == "success":
            if track is None or track.track_uid != outcome.track_uid:
                errors.append(
                    "successful grounding outcome has no matching grounded track"
                )
            elif (
                outcome.supported_frame_count != len(track.trajectory.observations)
                or outcome.iterations != track.diagnostics.iterations
            ):
                errors.append(
                    "grounding outcome support/iterations differ from grounded track"
                )
        elif track is not None:
            errors.append("failed grounding outcome has a grounded track")
        source = source_tracks.get(outcome.track_id)
        available_frames = {
            (item.frame_index, item.frame_id)
            for record, item in hypotheses
            if record.track_id == outcome.track_id
            and item.track_uid == outcome.track_uid
            and item.support_count >= config.min_correspondences
        }
        if source is not None:
            accepted = {
                (item.frame_index, item.frame_id)
                for item in source.observations
                if item.status is ObservationStatus.ACCEPTED
            }
            available_frames &= accepted
        if outcome.eligible_frame_count != len(available_frames):
            errors.append(
                "grounding outcome eligible count differs from configured "
                "persisted correspondence support"
            )
    return errors


def read_grounding_config(
    payload: Mapping[str, object], expected_hash: str
) -> GroundingConfig | None:
    """Bind the complete support policy to the terminal grounding config hash."""

    if payload.get("schema_version") != GROUNDING_OUTCOMES_SCHEMA_VERSION:
        return None
    snapshot = payload.get("grounding_config")
    if not isinstance(snapshot, dict) or set(snapshot) != {
        item.name for item in fields(GroundingConfig)
    }:
        raise ValueError(
            "grounding configuration snapshot must include exactly all fields"
        )
    config = GroundingConfig(**snapshot)
    if config_hash(config) != expected_hash:
        raise ValueError(
            "grounding configuration snapshot differs from configuration hash"
        )
    return config
