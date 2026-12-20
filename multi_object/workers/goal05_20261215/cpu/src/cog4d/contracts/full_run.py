"""Terminal full-run records joining correspondence, grounding, and composition."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from cog4d.contracts.geometry import ArrayArtifact, FileArtifact, PointCloudArtifact
from cog4d.contracts.grounding_outcome import GroundingTrackOutcome
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    JsonValue,
    validate_sha256,
)

FULL_RUN_SCHEMA_VERSION = "cog4d_full_run_v4"
LAYERED_FULL_RUN_SCHEMA_VERSION = "cog4d_full_run_v3"
LEGACY_FULL_RUN_SCHEMA_VERSION = "cog4d_full_run_v2"
CORRESPONDENCE_ARTIFACTS_SCHEMA_VERSION = "cog4d_correspondence_artifacts_v1"
GROUNDING_ARTIFACTS_SCHEMA_VERSION = "cog4d_grounding_artifacts_v2"
GROUNDING_OUTCOMES_SCHEMA_VERSION = "cog4d_grounding_artifacts_v3"
SCENE_EXPORTS_SCHEMA_VERSION = "cog4d_scene_exports_v1"


def _canonical_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer")
    return int(value)


def _validate_identity(
    *,
    sequence_id: str,
    track_id: int,
    track_uid: str,
) -> None:
    if not sequence_id or sequence_id.strip() != sequence_id:
        raise ContractError("sequence_id must be a non-empty trimmed string")
    if track_id < 0 or not track_uid or track_uid.strip() != track_uid:
        raise ContractError("invalid full-run track identity")
    validate_path_component(track_uid, "track_uid")


def _require_json_artifact(value: FileArtifact, name: str) -> None:
    if not isinstance(value, FileArtifact):
        raise ContractError(f"{name} must be a FileArtifact")
    if value.media_type != "application/json":
        raise ContractError(f"{name} must declare application/json")


@dataclass(frozen=True, slots=True)
class HypothesisArtifactRecord(JsonContract):
    """Persisted matcher output, lifting result, and render lookup for one view."""

    sequence_id: str
    track_id: int
    track_uid: str
    frame_id: str
    frame_index: int
    candidate_index: int
    pair_match_payload: FileArtifact
    correspondence_hypothesis: FileArtifact
    rendering_point_index: ArrayArtifact
    pair_match_payload_sha256: str
    hypothesis_sha256: str
    observation_source_pixels: ArrayArtifact | None = None
    rendering_pixels: ArrayArtifact | None = None
    pose_cue_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in ("track_id", "frame_index", "candidate_index"):
            object.__setattr__(self, name, _canonical_int(getattr(self, name), name))
        _validate_identity(
            sequence_id=self.sequence_id,
            track_id=self.track_id,
            track_uid=self.track_uid,
        )
        if (
            not self.frame_id
            or self.frame_id.strip() != self.frame_id
            or self.frame_index < 0
            or self.candidate_index < 0
        ):
            raise ContractError("invalid hypothesis frame/candidate identity")
        _require_json_artifact(self.pair_match_payload, "pair_match_payload")
        _require_json_artifact(
            self.correspondence_hypothesis, "correspondence_hypothesis"
        )
        if not isinstance(self.rendering_point_index, ArrayArtifact):
            raise ContractError("rendering_point_index must be an ArrayArtifact")
        if len(self.rendering_point_index.shape) != 2:
            raise ContractError("rendering_point_index must have shape [H, W]")
        try:
            point_index_dtype = np.dtype(self.rendering_point_index.dtype)
        except (TypeError, ValueError) as error:
            raise ContractError("rendering_point_index has an invalid dtype") from error
        if not np.issubdtype(point_index_dtype, np.integer):
            raise ContractError("rendering_point_index must use an integer dtype")
        for name in ("pair_match_payload_sha256", "hypothesis_sha256"):
            validate_sha256(getattr(self, name), name)
        if self.pose_cue_sha256 is not None:
            validate_sha256(self.pose_cue_sha256, "pose_cue_sha256")
        for name in ("observation_source_pixels", "rendering_pixels"):
            artifact = getattr(self, name)
            if artifact is None:
                continue
            if not isinstance(artifact, ArrayArtifact):
                raise ContractError(f"{name} must be an ArrayArtifact")
            if len(artifact.shape) != 2 or artifact.shape[1] != 2:
                raise ContractError(f"{name} must have shape [N, 2]")
            try:
                dtype = np.dtype(artifact.dtype)
            except (TypeError, ValueError) as error:
                raise ContractError(f"{name} has an invalid dtype") from error
            if not np.issubdtype(dtype, np.floating):
                raise ContractError(f"{name} must use a floating-point dtype")
        if (self.observation_source_pixels is None) != (self.rendering_pixels is None):
            raise ContractError(
                "lifted 2D endpoint artifacts must be supplied together"
            )
        if (
            self.observation_source_pixels is not None
            and self.rendering_pixels is not None
            and self.observation_source_pixels.shape[0]
            != self.rendering_pixels.shape[0]
        ):
            raise ContractError("lifted 2D endpoint artifacts must have equal length")


@dataclass(frozen=True, slots=True)
class GroundingArtifactRecord(JsonContract):
    """One persisted grounded track and its selected hypothesis digests."""

    sequence_id: str
    track_id: int
    track_uid: str
    grounded_track: FileArtifact
    grounded_track_sha256: str
    selected_hypothesis_sha256s: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(
            self,
            "selected_hypothesis_sha256s",
            tuple(self.selected_hypothesis_sha256s),
        )
        _validate_identity(
            sequence_id=self.sequence_id,
            track_id=self.track_id,
            track_uid=self.track_uid,
        )
        _require_json_artifact(self.grounded_track, "grounded_track")
        validate_sha256(self.grounded_track_sha256, "grounded_track_sha256")
        if not self.selected_hypothesis_sha256s:
            raise ContractError("grounding record requires selected hypotheses")
        for digest in self.selected_hypothesis_sha256s:
            validate_sha256(digest, "selected_hypothesis_sha256")
        if len(self.selected_hypothesis_sha256s) != len(
            set(self.selected_hypothesis_sha256s)
        ):
            raise ContractError("selected hypothesis digests must be unique")


@dataclass(frozen=True, slots=True)
class SceneExportRecord(JsonContract):
    """Materialized point-cloud view of one composed 4D scene frame."""

    sequence_id: str
    frame_id: str
    frame_index: int
    point_cloud: PointCloudArtifact

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        if (
            not self.sequence_id
            or self.sequence_id.strip() != self.sequence_id
            or not self.frame_id
            or self.frame_id.strip() != self.frame_id
            or self.frame_index < 0
        ):
            raise ContractError("invalid scene-export identity")
        if not isinstance(self.point_cloud, PointCloudArtifact):
            raise ContractError("scene export point_cloud has the wrong type")


@dataclass(frozen=True, slots=True)
class FullRunManifest(JsonContract):
    """Terminal provenance graph for one object-complete 4D reconstruction."""

    sequence_id: str
    foundation_run_manifest: FileArtifact
    correspondence_manifest: FileArtifact
    grounding_manifest: FileArtifact
    full_scene_manifest: FileArtifact
    hypotheses: tuple[HypothesisArtifactRecord, ...]
    grounding: tuple[GroundingArtifactRecord, ...]
    foundation_config_hash: str
    correspondence_config_hash: str
    grounding_config_hash: str
    composition_config_hash: str
    pose_initialization_manifest: FileArtifact | None = None
    scene_exports_manifest: FileArtifact | None = None
    scene_exports: tuple[SceneExportRecord, ...] = ()
    schema_version: str = FULL_RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("hypotheses", "grounding", "scene_exports"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.schema_version not in {
            FULL_RUN_SCHEMA_VERSION,
            LAYERED_FULL_RUN_SCHEMA_VERSION,
            LEGACY_FULL_RUN_SCHEMA_VERSION,
        }:
            raise ContractError(
                f"unsupported schema_version {self.schema_version!r}; expected "
                f"{FULL_RUN_SCHEMA_VERSION!r}, "
                f"{LAYERED_FULL_RUN_SCHEMA_VERSION!r}, or "
                f"{LEGACY_FULL_RUN_SCHEMA_VERSION!r}"
            )
        if not self.sequence_id or self.sequence_id.strip() != self.sequence_id:
            raise ContractError("full run requires a non-empty sequence_id")
        for name in (
            "foundation_run_manifest",
            "correspondence_manifest",
            "grounding_manifest",
            "full_scene_manifest",
        ):
            _require_json_artifact(getattr(self, name), name)
        if self.scene_exports_manifest is not None:
            _require_json_artifact(
                self.scene_exports_manifest,
                "scene_exports_manifest",
            )
        if self.pose_initialization_manifest is not None:
            _require_json_artifact(
                self.pose_initialization_manifest,
                "pose_initialization_manifest",
            )
        for name in (
            "foundation_config_hash",
            "correspondence_config_hash",
            "grounding_config_hash",
            "composition_config_hash",
        ):
            validate_sha256(getattr(self, name), name)
        if not self.hypotheses or not self.grounding:
            raise ContractError("full run requires correspondence and grounding")
        if self.schema_version == LEGACY_FULL_RUN_SCHEMA_VERSION:
            if self.scene_exports_manifest is None or not self.scene_exports:
                raise ContractError("legacy full run requires scene exports")
        elif (self.scene_exports_manifest is None) != (not self.scene_exports):
            raise ContractError(
                "scene_exports_manifest and scene_exports must be supplied together"
            )
        if self.schema_version == FULL_RUN_SCHEMA_VERSION:
            if self.pose_initialization_manifest is None:
                raise ContractError("v4 full run requires pose initialization")
            if any(item.pose_cue_sha256 is None for item in self.hypotheses):
                raise ContractError("v4 hypotheses require pose-cue provenance")
        elif self.pose_initialization_manifest is not None or any(
            item.pose_cue_sha256 is not None for item in self.hypotheses
        ):
            raise ContractError("pose initialization provenance requires v4")
        if any(item.sequence_id != self.sequence_id for item in self.hypotheses):
            raise ContractError("hypothesis records target a different sequence")
        if any(item.sequence_id != self.sequence_id for item in self.grounding):
            raise ContractError("grounding records target a different sequence")
        if any(item.sequence_id != self.sequence_id for item in self.scene_exports):
            raise ContractError("scene exports target a different sequence")
        hypothesis_keys = tuple(
            (item.track_id, item.frame_index, item.candidate_index)
            for item in self.hypotheses
        )
        if len(hypothesis_keys) != len(set(hypothesis_keys)):
            raise ContractError("hypothesis identities must be unique")
        hypothesis_hashes = tuple(item.hypothesis_sha256 for item in self.hypotheses)
        if len(hypothesis_hashes) != len(set(hypothesis_hashes)):
            raise ContractError("hypothesis digests must be unique")
        grounding_ids = tuple(item.track_id for item in self.grounding)
        grounding_uids = tuple(item.track_uid for item in self.grounding)
        if len(grounding_ids) != len(set(grounding_ids)) or len(grounding_uids) != len(
            set(grounding_uids)
        ):
            raise ContractError("grounding records must have unique track identities")
        known_hypotheses = set(hypothesis_hashes)
        if any(
            digest not in known_hypotheses
            for record in self.grounding
            for digest in record.selected_hypothesis_sha256s
        ):
            raise ContractError("grounding selects an unknown hypothesis digest")
        export_keys = tuple(
            (item.frame_index, item.frame_id) for item in self.scene_exports
        )
        if export_keys != tuple(sorted(export_keys)) or len(export_keys) != len(
            set(export_keys)
        ):
            raise ContractError(
                "scene exports require unique ascending frame identities"
            )


def correspondence_manifest_payload(
    *,
    sequence_id: str,
    config_hash: str,
    hypotheses: tuple[HypothesisArtifactRecord, ...],
) -> dict[str, JsonValue]:
    """Build the exact persisted correspondence-manifest envelope."""

    validate_sha256(config_hash, "correspondence config_hash")
    serialized_hypotheses: list[JsonValue] = []
    for item in hypotheses:
        payload = item.to_dict()
        if item.pose_cue_sha256 is None:
            payload.pop("pose_cue_sha256", None)
        serialized_hypotheses.append(payload)
    return {
        "schema_version": CORRESPONDENCE_ARTIFACTS_SCHEMA_VERSION,
        "sequence_id": sequence_id,
        "config_hash": config_hash,
        "hypotheses": serialized_hypotheses,
    }


def grounding_manifest_payload(
    *,
    sequence_id: str,
    config_hash: str,
    records: tuple[GroundingArtifactRecord, ...],
    outcomes: tuple[GroundingTrackOutcome, ...] | None = None,
    grounding_config: dict[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    """Build the exact persisted grounding-manifest envelope."""

    validate_sha256(config_hash, "grounding config_hash")
    payload: dict[str, JsonValue] = {
        "schema_version": GROUNDING_ARTIFACTS_SCHEMA_VERSION,
        "sequence_id": sequence_id,
        "config_hash": config_hash,
        "tracks": [item.to_dict() for item in records],
    }
    if outcomes is not None:
        if grounding_config is None:
            raise ContractError(
                "grounding outcomes require a complete configuration snapshot"
            )
        identities = [(item.track_id, item.track_uid) for item in outcomes]
        if len({item[0] for item in identities}) != len(identities) or len(
            {item[1] for item in identities}
        ) != len(identities):
            raise ContractError("grounding outcomes must have unique track identities")
        if any(item.sequence_id != sequence_id for item in outcomes):
            raise ContractError("grounding outcomes target a different sequence")
        succeeded = {
            (item.track_id, item.track_uid)
            for item in outcomes
            if item.status == "success"
        }
        if succeeded != {(item.track_id, item.track_uid) for item in records}:
            raise ContractError(
                "successful grounding outcomes differ from grounded records"
            )
        payload["schema_version"] = GROUNDING_OUTCOMES_SCHEMA_VERSION
        payload["outcomes"] = [item.to_dict() for item in outcomes]
        payload["grounding_config"] = grounding_config
    elif grounding_config is not None:
        raise ContractError(
            "legacy grounding manifest cannot include a configuration snapshot"
        )
    return payload


def scene_exports_manifest_payload(
    *,
    sequence_id: str,
    config_hash: str,
    records: tuple[SceneExportRecord, ...],
) -> dict[str, JsonValue]:
    """Build the exact persisted scene-export manifest envelope."""

    validate_sha256(config_hash, "composition config_hash")
    return {
        "schema_version": SCENE_EXPORTS_SCHEMA_VERSION,
        "sequence_id": sequence_id,
        "config_hash": config_hash,
        "frames": [item.to_dict() for item in records],
    }


def full_run_complete_payload(
    *,
    manifest: FullRunManifest,
    full_run_manifest_sha256: str,
    scene_frame_count: int | None = None,
) -> dict[str, JsonValue]:
    """Build the exact terminal marker accepted by the full-run verifier."""

    validate_sha256(full_run_manifest_sha256, "full_run_manifest_sha256")
    if manifest.schema_version == LEGACY_FULL_RUN_SCHEMA_VERSION:
        return {
            "schema_version": "cog4d_full_run_complete_v2",
            "status": "success",
            "sequence_id": manifest.sequence_id,
            "full_run_manifest_sha256": full_run_manifest_sha256,
            "foundation_run_manifest_sha256": manifest.foundation_run_manifest.sha256,
            "counts": {
                "hypotheses": len(manifest.hypotheses),
                "grounded_tracks": len(manifest.grounding),
                "scene_frames": len(manifest.scene_exports),
            },
        }
    if scene_frame_count is None:
        raise ContractError("scene_frame_count is required for a layered marker")
    scene_frame_count = _canonical_int(scene_frame_count, "scene_frame_count")
    if scene_frame_count < 1:
        raise ContractError("scene_frame_count must be positive")
    payload: dict[str, JsonValue] = {
        "schema_version": (
            "cog4d_full_run_complete_v4"
            if manifest.schema_version == FULL_RUN_SCHEMA_VERSION
            else "cog4d_full_run_complete_v3"
        ),
        "status": "success",
        "sequence_id": manifest.sequence_id,
        "full_run_manifest_sha256": full_run_manifest_sha256,
        "foundation_run_manifest_sha256": manifest.foundation_run_manifest.sha256,
        "counts": {
            "hypotheses": len(manifest.hypotheses),
            "grounded_tracks": len(manifest.grounding),
            "scene_states": scene_frame_count,
            "materialized_scene_frames": len(manifest.scene_exports),
        },
    }
    if manifest.schema_version == FULL_RUN_SCHEMA_VERSION:
        counts = payload["counts"]
        assert isinstance(counts, dict)
        counts["pose_initialized_hypotheses"] = len(manifest.hypotheses)
        counts["pose_cues_used"] = len(
            {item.pose_cue_sha256 for item in manifest.hypotheses}
        )
    return payload
