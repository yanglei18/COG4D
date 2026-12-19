"""Input sequence and stable object-query contracts."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral, Real
from pathlib import Path

from cog4d.contracts.identifiers import validate_path_component
from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    canonical_json_bytes,
    validate_schema_version,
    validate_sha256,
)

SEQUENCE_SCHEMA_VERSION = "cog4d_sequence_v1"
OBJECT_QUERIES_SCHEMA_VERSION = "cog4d_object_queries_v1"


class QueryKind(StrEnum):
    TEXT = "text"
    BOX = "box"
    POINT = "point"


def _validate_identifier(value: str, name: str) -> None:
    if not value or value.strip() != value:
        raise ContractError(f"{name} must be a non-empty trimmed string")
    if any(character.isspace() or character in "/\\" for character in value):
        raise ContractError(f"{name} cannot contain whitespace or path separators")


def _canonical_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer")
    return int(value)


def _canonical_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class FrameRecord(JsonContract):
    """One RGB frame in the only authoritative sequence order."""

    frame_id: str
    frame_index: int
    camera_id: str
    rgb_path: str
    width: int
    height: int
    sha256: str
    timestamp: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frame_index", _canonical_int(self.frame_index, "frame_index")
        )
        object.__setattr__(self, "width", _canonical_int(self.width, "width"))
        object.__setattr__(self, "height", _canonical_int(self.height, "height"))
        if self.timestamp is not None:
            object.__setattr__(
                self, "timestamp", _canonical_float(self.timestamp, "timestamp")
            )
        validate_path_component(self.frame_id, "frame_id")
        _validate_identifier(self.camera_id, "camera_id")
        if self.frame_index < 0:
            raise ContractError("frame_index must be non-negative")
        if not self.rgb_path:
            raise ContractError("rgb_path must be non-empty")
        if self.width < 1 or self.height < 1:
            raise ContractError("frame width and height must be positive")
        validate_sha256(self.sha256, "frame sha256")
        if self.timestamp is not None and self.timestamp < 0:
            raise ContractError("timestamp must be non-negative when provided")

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        frame_id: str,
        frame_index: int,
        camera_id: str,
        width: int,
        height: int,
        timestamp: float | None = None,
    ) -> FrameRecord:
        source = Path(path)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        return cls(
            frame_id=frame_id,
            frame_index=frame_index,
            camera_id=camera_id,
            rgb_path=str(source),
            width=width,
            height=height,
            sha256=digest,
            timestamp=timestamp,
        )


SequenceFrame = FrameRecord
FrameManifest = FrameRecord


@dataclass(frozen=True, slots=True)
class SequenceManifest(JsonContract):
    sequence_id: str
    frames: tuple[FrameRecord, ...]
    schema_version: str = SEQUENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", tuple(self.frames))
        validate_schema_version(self.schema_version, SEQUENCE_SCHEMA_VERSION)
        _validate_identifier(self.sequence_id, "sequence_id")
        if not self.frames:
            raise ContractError("SequenceManifest must contain at least one frame")
        frame_ids = tuple(frame.frame_id for frame in self.frames)
        if len(frame_ids) != len(set(frame_ids)):
            raise ContractError("SequenceManifest frame_id values must be unique")
        indices = tuple(frame.frame_index for frame in self.frames)
        if indices != tuple(range(len(self.frames))):
            raise ContractError(
                "SequenceManifest frames must be stored in contiguous frame_index "
                "order starting at zero"
            )
        cameras = {frame.camera_id for frame in self.frames}
        if len(cameras) != 1:
            raise ContractError(
                "COG4D V1 requires exactly one camera_id per SequenceManifest; "
                f"received {sorted(cameras)}"
            )

    @property
    def camera_id(self) -> str:
        return self.frames[0].camera_id

    @property
    def ordered_frame_ids(self) -> tuple[str, ...]:
        return tuple(frame.frame_id for frame in self.frames)

    def frame(self, frame_id: str) -> FrameRecord:
        for item in self.frames:
            if item.frame_id == frame_id:
                return item
        raise KeyError(frame_id)


@dataclass(frozen=True, slots=True)
class QueryPayload(JsonContract):
    """Typed prompt payload shared by text, box, and point queries."""

    text: str | None = None
    box_xyxy: tuple[float, float, float, float] | None = None
    points_xy: tuple[tuple[float, float], ...] = ()
    point_labels: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.text is not None:
            text = self.text.strip()
            if not text:
                raise ContractError("query text must be non-empty when provided")
            object.__setattr__(self, "text", text)
        if self.box_xyxy is not None:
            box = tuple(
                _canonical_float(value, "box coordinate") for value in self.box_xyxy
            )
            if len(box) != 4:
                raise ContractError("box_xyxy must contain four coordinates")
            object.__setattr__(self, "box_xyxy", box)
            x0, y0, x1, y1 = box
            if x1 <= x0 or y1 <= y0:
                raise ContractError("box_xyxy must have positive width and height")
        points = tuple(
            tuple(_canonical_float(value, "point coordinate") for value in point)
            for point in self.points_xy
        )
        if any(len(point) != 2 for point in points):
            raise ContractError("each points_xy item must contain two coordinates")
        labels = tuple(
            _canonical_int(label, "point label") for label in self.point_labels
        )
        object.__setattr__(self, "points_xy", points)
        object.__setattr__(self, "point_labels", labels)
        if len(self.points_xy) != len(self.point_labels):
            raise ContractError("points_xy and point_labels must have equal length")
        if any(label not in {0, 1} for label in self.point_labels):
            raise ContractError("point_labels must contain only 0 or 1")


def stable_query_id(
    *,
    camera_id: str,
    seed_frame_id: str,
    kind: QueryKind,
    payload: QueryPayload,
    threshold: float,
    track_token: str | None = None,
) -> str:
    """Derive an order-independent ID from the semantic query payload."""

    try:
        resolved_kind = QueryKind(kind)
    except ValueError as error:
        raise ContractError(f"unsupported query kind: {kind!r}") from error
    digest = hashlib.sha256(
        canonical_json_bytes(
            {
                "camera_id": camera_id,
                "seed_frame_id": seed_frame_id,
                "kind": resolved_kind.value,
                "payload": payload.to_dict(),
                "threshold": _canonical_float(threshold, "query threshold"),
                "track_token": track_token,
            }
        )
    ).hexdigest()
    return f"query_{digest[:20]}"


@dataclass(frozen=True, slots=True)
class ObjectQuery(JsonContract):
    query_id: str
    camera_id: str
    seed_frame_id: str
    kind: QueryKind
    payload: QueryPayload
    threshold: float
    track_token: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "kind", QueryKind(self.kind))
        except ValueError as error:
            raise ContractError(f"unsupported query kind: {self.kind!r}") from error
        object.__setattr__(
            self, "threshold", _canonical_float(self.threshold, "query threshold")
        )
        _validate_identifier(self.query_id, "query_id")
        _validate_identifier(self.camera_id, "camera_id")
        _validate_identifier(self.seed_frame_id, "seed_frame_id")
        if not 0.0 <= self.threshold <= 1.0:
            raise ContractError("query threshold must be in [0, 1]")
        if self.track_token is not None:
            _validate_identifier(self.track_token, "track_token")
        if self.kind is QueryKind.TEXT and self.payload.text is None:
            raise ContractError("text queries require payload.text")
        if self.kind is QueryKind.BOX and self.payload.box_xyxy is None:
            raise ContractError("box queries require payload.box_xyxy")
        if self.kind is QueryKind.POINT and not self.payload.points_xy:
            raise ContractError("point queries require payload.points_xy")

    @classmethod
    def create(
        cls,
        *,
        camera_id: str,
        seed_frame_id: str,
        kind: QueryKind,
        payload: QueryPayload,
        threshold: float,
        track_token: str | None = None,
        query_id: str | None = None,
    ) -> ObjectQuery:
        resolved_id = query_id or stable_query_id(
            camera_id=camera_id,
            seed_frame_id=seed_frame_id,
            kind=kind,
            payload=payload,
            threshold=threshold,
            track_token=track_token,
        )
        return cls(
            query_id=resolved_id,
            camera_id=camera_id,
            seed_frame_id=seed_frame_id,
            kind=kind,
            payload=payload,
            threshold=threshold,
            track_token=track_token,
        )


@dataclass(frozen=True, slots=True)
class ObjectQueries(JsonContract):
    sequence_id: str
    queries: tuple[ObjectQuery, ...]
    schema_version: str = OBJECT_QUERIES_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "queries", tuple(self.queries))
        validate_schema_version(self.schema_version, OBJECT_QUERIES_SCHEMA_VERSION)
        _validate_identifier(self.sequence_id, "sequence_id")
        if not self.queries:
            raise ContractError("ObjectQueries must contain at least one query")
        query_ids = tuple(query.query_id for query in self.queries)
        if len(query_ids) != len(set(query_ids)):
            raise ContractError("ObjectQuery query_id values must be unique")
        cameras = {query.camera_id for query in self.queries}
        if len(cameras) != 1:
            raise ContractError("COG4D V1 ObjectQueries must target exactly one camera")

    def validate_against(self, sequence: SequenceManifest) -> None:
        if self.sequence_id != sequence.sequence_id:
            raise ContractError("query and sequence IDs do not match")
        frame_ids = set(sequence.ordered_frame_ids)
        for query in self.queries:
            if query.camera_id != sequence.camera_id:
                raise ContractError(
                    f"query {query.query_id} targets camera {query.camera_id!r}, "
                    f"expected {sequence.camera_id!r}"
                )
            if query.seed_frame_id not in frame_ids:
                raise ContractError(
                    f"query {query.query_id} seed frame is absent from the sequence"
                )


def persistent_track_uid(
    *,
    camera_id: str,
    query_id: str,
    track_token: str | None,
    native_object_id: str | int,
) -> str:
    """Derive a stable UID before assigning compact sorted integer IDs."""

    identity = track_token if track_token is not None else str(native_object_id)
    digest = hashlib.sha256(
        canonical_json_bytes(
            {
                "camera_id": camera_id,
                "query_id": query_id,
                "object_identity": identity,
            }
        )
    ).hexdigest()
    return f"track_{digest[:20]}"
