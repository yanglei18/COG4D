"""Deterministic CPU-only implementations of all three backend boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from cog4d.backends.mock_data import (
    make_bbox_track_arrays,
    make_colored_uv_sphere,
    make_geometry_arrays,
)
from cog4d.backends.registry import register_backend
from cog4d.contracts.completion import (
    CanonicalMeshPayload,
    CanonicalObjectPayload,
    CompletionRequest,
    CompletionStatus,
    CompletionTransform,
)
from cog4d.contracts.correspondence import (
    PairMatchPayload,
    PairMatchRequest,
    PixelMatch,
)
from cog4d.contracts.geometry import (
    BackendProvenance,
    CoordinateMetadata,
    GeometryFrame,
    GeometrySequence,
    Handedness,
)
from cog4d.contracts.sequence import (
    ObjectQueries,
    ObjectQuery,
    QueryKind,
    SequenceManifest,
    persistent_track_uid,
)
from cog4d.contracts.tracks import (
    ObjectTrack,
    TrackObservation,
    TrackSet,
)

_LOCAL_COORDINATE = CoordinateMetadata(
    space="camera_local_raw",
    axes=("x_right", "y_down", "z_forward"),
    handedness=Handedness.RIGHT,
    units="scene_relative",
    glb_vertices="requires_explicit_camera_to_glb_conversion",
    pose_semantics="camera-local OpenCV-style pointmap",
)
_WORLD_COORDINATE = CoordinateMetadata(
    space="mock_world",
    axes=("x_right", "y_down", "z_forward"),
    handedness=Handedness.RIGHT,
    units="scene_relative",
    glb_vertices="requires_explicit_world_to_glb_conversion",
    pose_semantics="T_world_from_camera",
)
_CANONICAL_COORDINATE = CoordinateMetadata(
    space="canonical_object",
    axes=("x_right", "y_up", "z_forward"),
    handedness=Handedness.RIGHT,
    units="canonical",
    glb_vertices="stored_as_declared",
    pose_semantics="completion metadata; not scene grounding",
)


class _ConfiguredMockBackend:
    """Keep a defensive, immutable copy of the cfg-only constructor input."""

    def __init__(self, cfg: Mapping[str, object]) -> None:
        self._cfg = MappingProxyType(dict(cfg))

    def _option(self, name: str, default: object) -> object:
        if name in self._cfg:
            return self._cfg[name]
        options = self._cfg.get("options")
        if isinstance(options, Mapping) and name in options:
            return options[name]
        return default

    def _provenance(self, name: str) -> BackendProvenance:
        config_hash = self._option("config_hash", None)
        if config_hash is not None and not isinstance(config_hash, str):
            raise TypeError("mock backend config_hash must be a string or null")
        backend_name = self._option("name", name)
        source_commit = self._option("source_commit", "builtin")
        checkpoint_sha256 = self._option("checkpoint_sha256", None)
        if not isinstance(backend_name, str) or not backend_name:
            raise TypeError("mock backend name must be a non-empty string")
        if source_commit is not None and not isinstance(source_commit, str):
            raise TypeError("mock backend source_commit must be a string or null")
        if checkpoint_sha256 is not None and not isinstance(checkpoint_sha256, str):
            raise TypeError("mock checkpoint_sha256 must be a string or null")
        checkpoint_id = checkpoint_sha256 or source_commit or backend_name
        return BackendProvenance(
            name=backend_name,
            source_commit=source_commit,
            checkpoint_id=checkpoint_id,
            checkpoint_sha256=checkpoint_sha256,
            config_hash=config_hash,
            device="cpu",
            dtype="float32",
        )


@register_backend("geometry", "mock")
class MockSceneGeometryBackend(_ConfiguredMockBackend):
    """Generate analytic local pointmaps, confidence, poses, and world points."""

    def reconstruct(self, sequence: SequenceManifest) -> GeometrySequence:
        translation_step = _finite_float(
            self._option("translation_step", 0.05),
            "translation_step",
        )
        frames: list[GeometryFrame] = []
        for record in sequence.frames:
            arrays = make_geometry_arrays(
                frame_index=record.frame_index,
                height=record.height,
                width=record.width,
                translation_step=translation_step,
            )
            frames.append(
                GeometryFrame(
                    frame_id=record.frame_id,
                    frame_index=record.frame_index,
                    pointmap=arrays.pointmap,
                    confidence=arrays.confidence,
                    validity=arrays.validity,
                    c2w=arrays.c2w,
                    world_points=arrays.world_points,
                    coordinate=_WORLD_COORDINATE,
                    raw_confidence=arrays.raw_confidence,
                    source_resolution=(record.width, record.height),
                    processed_resolution=(record.width, record.height),
                    local_coordinate=_LOCAL_COORDINATE,
                )
            )
        return GeometrySequence(
            sequence_id=sequence.sequence_id,
            frames=tuple(frames),
            backend=self._provenance("mock_geometry"),
        )


@register_backend("tracking", "mock")
class MockVideoTrackerBackend(_ConfiguredMockBackend):
    """Rasterize each bbox query over every frame in manifest order."""

    def track(
        self,
        sequence: SequenceManifest,
        queries: ObjectQueries,
    ) -> TrackSet:
        queries.validate_against(sequence)
        motion = _integer(
            self._option("motion_pixels_per_frame", 0),
            "motion_pixels_per_frame",
        )
        normalized = _boolean(
            self._option("bbox_normalized", False),
            "bbox_normalized",
        )
        uid_queries: list[tuple[str, ObjectQuery]] = []
        for query in queries.queries:
            if query.kind is not QueryKind.BOX or query.payload.box_xyxy is None:
                raise ValueError(
                    "MockVideoTrackerBackend supports bbox queries only; "
                    f"query {query.query_id!r} has kind {query.kind.value!r}."
                )
            native_object_id = query.track_token or query.query_id
            track_uid = persistent_track_uid(
                camera_id=query.camera_id,
                query_id=query.query_id,
                track_token=query.track_token,
                native_object_id=native_object_id,
            )
            uid_queries.append((track_uid, query))

        tracks: list[ObjectTrack] = []
        ordered_queries = sorted(uid_queries, key=lambda item: item[0])
        for track_id, (track_uid, query) in enumerate(ordered_queries):
            seed_frame_index = sequence.frame(query.seed_frame_id).frame_index
            bbox = query.payload.box_xyxy
            if bbox is None:
                raise AssertionError("bbox query was validated without a bbox")
            observations: list[TrackObservation] = []
            for frame in sequence.frames:
                arrays = make_bbox_track_arrays(
                    bbox,
                    frame.height,
                    frame.width,
                    frame_offset=frame.frame_index - seed_frame_index,
                    motion_pixels_per_frame=motion,
                    normalized=normalized,
                )
                observations.append(
                    TrackObservation(
                        frame_id=frame.frame_id,
                        frame_index=frame.frame_index,
                        mask=arrays.mask,
                        score=arrays.score,
                        bbox_xyxy=arrays.bbox_xyxy,
                        native_object_id=query.track_token or query.query_id,
                    )
                )
            tracks.append(
                ObjectTrack(
                    track_id=track_id,
                    track_uid=track_uid,
                    query_id=query.query_id,
                    camera_id=query.camera_id,
                    observations=tuple(observations),
                    semantic_label=query.payload.text,
                    track_token=query.track_token,
                )
            )

        return TrackSet(
            sequence_id=sequence.sequence_id,
            tracks=tuple(tracks),
            backend=self._provenance("mock_tracking"),
        )


@register_backend("completion", "mock")
class MockObjectCompletionBackend(_ConfiguredMockBackend):
    """Return one deterministic, colored canonical UV-sphere mesh."""

    def complete(self, request: CompletionRequest) -> CanonicalObjectPayload:
        latitude_segments = _integer(
            self._option("latitude_segments", 12),
            "latitude_segments",
        )
        longitude_segments = _integer(
            self._option("longitude_segments", 16),
            "longitude_segments",
        )
        radius = _finite_float(self._option("radius", 0.5), "radius")
        arrays = make_colored_uv_sphere(
            latitude_segments=latitude_segments,
            longitude_segments=longitude_segments,
            radius=radius,
        )
        if len(arrays.vertices) <= 100 or len(arrays.faces) <= 100:
            raise ValueError(
                "Mock completion mesh must contain more than 100 vertices and faces."
            )
        mesh = CanonicalMeshPayload(
            vertices=arrays.vertices,
            faces=arrays.faces,
            colors=arrays.colors,
        )
        return CanonicalObjectPayload(
            track_id=request.track_id,
            track_uid=request.track_uid,
            status=CompletionStatus.SUCCESS,
            mesh=mesh,
            actual_reference_frame=request.candidates[0].frame_id,
            coordinate=_CANONICAL_COORDINATE,
            transform=CompletionTransform(),
            backend=self._provenance("mock_completion"),
        )


@register_backend("matching", "mock")
class MockDenseMatcherBackend(_ConfiguredMockBackend):
    """Return a deterministic grid of same-normalized-position matches."""

    def match(self, request: PairMatchRequest) -> PairMatchPayload:
        columns = _integer(self._option("columns", 4), "columns")
        rows = _integer(self._option("rows", 4), "rows")
        if columns < 2 or rows < 2:
            raise ValueError("mock matching grid requires at least 2 rows and columns")
        matches = self._valid_support_matches(request, rows * columns)
        if not matches:
            matches = self._grid_matches(request, rows, columns)
        return PairMatchPayload(
            request=request,
            matches=matches,
            backend=self._provenance("mock_matching"),
        )

    def _valid_support_matches(
        self, request: PairMatchRequest, count: int
    ) -> tuple[PixelMatch, ...]:
        root_value = self._option("artifact_root", None)
        if (
            not isinstance(root_value, str)
            or request.observation_mask is None
            or request.rendering_validity is None
        ):
            return ()
        root = Path(root_value).resolve()
        observation = _load_inside(root, request.observation_mask.path)
        rendering = _load_inside(root, request.rendering_validity.path)
        observation_rows, observation_columns = np.where(observation.astype(bool))
        rendering_rows, rendering_columns = np.where(rendering.astype(bool))
        support = min(len(observation_rows), len(rendering_rows), count)
        if support < 1:
            return ()
        observation_indices = np.linspace(
            0, len(observation_rows) - 1, support, dtype=np.int64
        )
        rendering_indices = np.linspace(
            0, len(rendering_rows) - 1, support, dtype=np.int64
        )
        return tuple(
            PixelMatch(
                observation_pixel=(
                    float(observation_columns[observation_index]),
                    float(observation_rows[observation_index]),
                ),
                rendering_pixel=(
                    float(rendering_columns[rendering_index]),
                    float(rendering_rows[rendering_index]),
                ),
                confidence=1.0,
            )
            for observation_index, rendering_index in zip(
                observation_indices, rendering_indices, strict=True
            )
        )

    @staticmethod
    def _grid_matches(
        request: PairMatchRequest, rows: int, columns: int
    ) -> tuple[PixelMatch, ...]:
        observation_width, observation_height = (
            request.observation_grid.processed_resolution
        )
        rendering_width, rendering_height = request.rendering_grid.processed_resolution
        return tuple(
            PixelMatch(
                observation_pixel=(
                    float(column * (observation_width - 1) / (columns - 1)),
                    float(row * (observation_height - 1) / (rows - 1)),
                ),
                rendering_pixel=(
                    float(column * (rendering_width - 1) / (columns - 1)),
                    float(row * (rendering_height - 1) / (rows - 1)),
                ),
                confidence=1.0,
            )
            for row in range(rows)
            for column in range(columns)
        )


def _load_inside(root: Path, relative_path: str) -> NDArray[np.generic]:
    path = (root / relative_path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"mock matcher artifact escapes root: {relative_path}")
    return np.asarray(np.load(path, allow_pickle=False))


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"mock backend option {name} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"mock backend option {name} must be finite")
    return result


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"mock backend option {name} must be an integer")
    return value


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"mock backend option {name} must be boolean")
    return value
