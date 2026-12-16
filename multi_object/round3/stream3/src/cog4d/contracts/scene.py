"""Composed object-complete 4D scene contracts."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from cog4d.contracts.geometry import CoordinateMetadata, PointCloudArtifact
from cog4d.contracts.grounding import (
    GroundedObservation,
    GroundedTrack,
    RigidTransform,
)
from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    JsonValue,
    validate_schema_version,
    validate_sha256,
)

FULL_SCENE_SCHEMA_VERSION = "cog4d_full_scene_v3"


def _canonical_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer")
    return int(value)


def _canonical_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class SceneObjectState(JsonContract):
    """One grounded or explicitly interpolated object placement."""

    track_id: int
    track_uid: str
    shared_scale: float
    pose: RigidTransform
    selected_candidate_index: int
    state_source: str = "grounded_observation"
    scale: float | None = None

    @property
    def effective_scale(self) -> float:
        """Placement scale, with legacy shared-scale fallback."""
        return self.shared_scale if self.scale is None else self.scale

    def to_dict(self) -> dict[str, JsonValue]:
        result = JsonContract.to_dict(self)
        if self.scale is None:
            result.pop("scale")
        return result

    def __post_init__(self) -> None:
        if self.scale is not None:
            object.__setattr__(self, "scale", _canonical_float(self.scale, "scale"))
            if self.scale <= 0.0:
                raise ContractError("scene object scale must be positive")
        object.__setattr__(self, "track_id", _canonical_int(self.track_id, "track_id"))
        object.__setattr__(
            self,
            "shared_scale",
            _canonical_float(self.shared_scale, "shared_scale"),
        )
        object.__setattr__(
            self,
            "selected_candidate_index",
            _canonical_int(self.selected_candidate_index, "selected_candidate_index"),
        )
        if (
            self.track_id < 0
            or not isinstance(self.track_uid, str)
            or not self.track_uid
        ):
            raise ContractError("invalid scene object identity")
        validate_path_component(self.track_uid, "track_uid")
        if not isinstance(self.pose, RigidTransform):
            raise ContractError("scene object pose must be RigidTransform")
        if self.shared_scale <= 0.0:
            raise ContractError("scene object shared_scale must be positive")
        if self.selected_candidate_index < 0:
            raise ContractError("selected_candidate_index must be non-negative")
        if self.state_source not in {
            "grounded_observation",
            "temporal_interpolation",
        }:
            raise ContractError("unsupported scene object state_source")


@dataclass(frozen=True, slots=True)
class SceneFrame(JsonContract):
    """All grounded object states supported at one source timestamp."""

    frame_id: str
    frame_index: int
    timestamp_seconds: float
    objects: tuple[SceneObjectState, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        object.__setattr__(
            self,
            "timestamp_seconds",
            _canonical_float(self.timestamp_seconds, "timestamp_seconds"),
        )
        if not isinstance(self.objects, tuple | list):
            raise ContractError("scene frame objects must be an array")
        object.__setattr__(self, "objects", tuple(self.objects))
        if (
            not isinstance(self.frame_id, str)
            or not self.frame_id
            or self.frame_id.strip() != self.frame_id
            or self.frame_index < 0
            or self.timestamp_seconds < 0.0
        ):
            raise ContractError("invalid scene-frame identity")
        if any(not isinstance(item, SceneObjectState) for item in self.objects):
            raise ContractError("scene frame contains a non-SceneObjectState item")
        track_ids = tuple(item.track_id for item in self.objects)
        track_uids = tuple(item.track_uid for item in self.objects)
        if len(track_ids) != len(set(track_ids)):
            raise ContractError("scene frame track IDs must be unique")
        if len(track_uids) != len(set(track_uids)):
            raise ContractError("scene frame track UIDs must be unique")
        if track_ids != tuple(sorted(track_ids)):
            raise ContractError("scene frame objects must be sorted by track_id")


@dataclass(frozen=True, slots=True)
class FullSceneManifest(JsonContract):
    """Observed environment plus persistent complete objects over time."""

    sequence_id: str
    coordinate: CoordinateMetadata
    observed_environment: PointCloudArtifact
    tracks: tuple[GroundedTrack, ...]
    frames: tuple[SceneFrame, ...]
    sequence_manifest_sha256: str
    decomposition_manifest_sha256: str
    completion_manifest_sha256: str
    completion_config_hash: str
    grounding_config_hash: str
    schema_version: str = FULL_SCENE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.tracks, tuple | list):
            raise ContractError("full-scene tracks must be an array")
        if not isinstance(self.frames, tuple | list):
            raise ContractError("full-scene frames must be an array")
        object.__setattr__(self, "tracks", tuple(self.tracks))
        object.__setattr__(self, "frames", tuple(self.frames))
        validate_schema_version(self.schema_version, FULL_SCENE_SCHEMA_VERSION)
        if (
            not isinstance(self.sequence_id, str)
            or not self.sequence_id
            or self.sequence_id.strip() != self.sequence_id
            or not self.frames
        ):
            raise ContractError("full scene requires a sequence ID and frames")
        if not isinstance(self.coordinate, CoordinateMetadata):
            raise ContractError("full-scene coordinate has the wrong type")
        if not isinstance(self.observed_environment, PointCloudArtifact):
            raise ContractError("observed_environment must be PointCloudArtifact")
        if any(not isinstance(item, GroundedTrack) for item in self.tracks):
            raise ContractError("full scene contains a non-GroundedTrack item")
        if any(not isinstance(item, SceneFrame) for item in self.frames):
            raise ContractError("full scene contains a non-SceneFrame item")
        for name in (
            "sequence_manifest_sha256",
            "decomposition_manifest_sha256",
            "completion_manifest_sha256",
            "completion_config_hash",
            "grounding_config_hash",
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ContractError(f"{name} must be a string")
            validate_sha256(value, name)
        if self.observed_environment.coordinate != self.coordinate:
            raise ContractError(
                "observed environment and full scene must share coordinates"
            )

        track_ids = tuple(item.track_id for item in self.tracks)
        track_uids = tuple(item.track_uid for item in self.tracks)
        if len(track_ids) != len(set(track_ids)):
            raise ContractError("full-scene track IDs must be unique")
        if len(track_uids) != len(set(track_uids)):
            raise ContractError("full-scene track UIDs must be unique")
        if track_ids != tuple(sorted(track_ids)):
            raise ContractError("full-scene tracks must be sorted by track_id")
        for track in self.tracks:
            if track.sequence_id != self.sequence_id:
                raise ContractError("grounded track sequence does not match full scene")
            if track.scene_coordinate != self.coordinate:
                raise ContractError(
                    "grounded track and full scene must share scene coordinates"
                )
            if track.completion_manifest_sha256 != self.completion_manifest_sha256:
                raise ContractError(
                    "grounded track completion manifest does not match full scene"
                )
            if track.completion_config_hash != self.completion_config_hash:
                raise ContractError(
                    "grounded track completion config does not match full scene"
                )
            if track.grounding_config_hash != self.grounding_config_hash:
                raise ContractError(
                    "grounded track grounding config does not match full scene"
                )

        frame_indices = tuple(item.frame_index for item in self.frames)
        frame_ids = tuple(item.frame_id for item in self.frames)
        if frame_indices != tuple(range(len(self.frames))):
            raise ContractError("full-scene frames must be contiguous manifest order")
        if len(frame_ids) != len(set(frame_ids)):
            raise ContractError("full-scene frame IDs must be unique")
        self._validate_scene_states()

    def _validate_scene_states(self) -> None:
        track_by_id = {item.track_id: item for item in self.tracks}
        expected: dict[tuple[int, int], GroundedObservation] = {}
        for track in self.tracks:
            for grounded_observation in track.trajectory.observations:
                expected[
                    (track.track_id, grounded_observation.frame_index)
                ] = grounded_observation

        observed_keys: set[tuple[int, int]] = set()
        for frame in self.frames:
            for state in frame.objects:
                key = (state.track_id, frame.frame_index)
                if state.track_id not in track_by_id:
                    raise ContractError(
                        "scene object state has no persistent grounded track"
                    )
                track = track_by_id[state.track_id]
                if state.track_uid != track.track_uid:
                    raise ContractError("scene object track UID disagrees with track")
                if state.shared_scale != track.shared_scale:
                    raise ContractError("scene object scale disagrees with track")
                observation = expected.get(key)
                if track.scale_mode == "shared" and state.scale is not None:
                    raise ContractError("shared-scale scene has observation scale")
                if track.scale_mode == "per_observation" and state.scale is None:
                    raise ContractError("per-observation scene is missing scale")
                if observation is None:
                    if state.state_source != "temporal_interpolation":
                        raise ContractError(
                            "scene state without grounded evidence must be marked "
                            "as temporal interpolation"
                        )
                    continue
                if state.state_source != "grounded_observation":
                    raise ContractError(
                        "evidence-backed scene state must be marked as grounded"
                    )
                if observation.frame_id != frame.frame_id:
                    raise ContractError("scene and trajectory frame IDs disagree")
                if observation.timestamp_seconds != frame.timestamp_seconds:
                    raise ContractError("scene and trajectory timestamps disagree")
                if state.pose != observation.pose:
                    raise ContractError("scene object pose disagrees with trajectory")
                if state.scale != observation.scale:
                    raise ContractError("scene object scale disagrees with observation")
                if (
                    state.selected_candidate_index
                    != observation.selected_candidate_index
                ):
                    raise ContractError(
                        "scene object candidate disagrees with trajectory"
                    )
                observed_keys.add(key)
        if observed_keys != set(expected):
            raise ContractError(
                "every grounded observation must appear in exactly one scene frame"
            )


FullScene = FullSceneManifest
