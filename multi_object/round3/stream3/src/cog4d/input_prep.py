"""Build validated, hashed sequence and object-query input manifests."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from cog4d.contracts import (
    ContractError,
    FrameRecord,
    ObjectQueries,
    ObjectQuery,
    QueryKind,
    QueryPayload,
    SequenceManifest,
)
from cog4d.contracts.serialization import validate_sha256

_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
_FRAME_FIELDS = frozenset({"path", "frame_id", "timestamp", "sha256"})
_QUERY_FIELDS = frozenset(
    {
        "kind",
        "type",
        "seed_frame_id",
        "threshold",
        "track_token",
        "query_id",
        "payload",
        "text",
        "box",
        "box_xyxy",
        "point",
        "points_xy",
        "point_labels",
    }
)
_PAYLOAD_FIELDS = frozenset(
    {"text", "box", "box_xyxy", "point", "points_xy", "point_labels"}
)


@dataclass(frozen=True, slots=True)
class FrameInputSpec:
    """One ordered source-frame row before image metadata is materialized."""

    path: Path
    frame_id: str
    timestamp: float | None = None
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class QueryInputSpec:
    """One typed query row with defaults resolved."""

    kind: QueryKind
    seed_frame_id: str
    payload: QueryPayload
    threshold: float
    track_token: str | None = None
    query_id: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedInputs:
    """Validated manifests and the two paths written for pipeline consumption."""

    sequence: SequenceManifest
    queries: ObjectQueries
    sequence_path: Path
    queries_path: Path


def _json_rows(path: Path, label: str) -> list[Mapping[str, object]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label} JSON {path}: {error}") from error
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} JSON root must be a non-empty array")
    rows: list[Mapping[str, object]] = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} row {index} must be an object")
        rows.append(row)
    return rows


def _reject_unknown_fields(
    row: Mapping[str, object],
    allowed: frozenset[str],
    *,
    label: str,
    index: int,
) -> None:
    unknown = sorted(set(row) - allowed)
    if unknown:
        message = f"{label} row {index} has unknown fields: {', '.join(unknown)}"
        raise ValueError(message)


def _number(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def load_frame_specs(path: str | Path) -> tuple[FrameInputSpec, ...]:
    """Decode a strict ordered frame-spec JSON array."""

    source = Path(path).expanduser().resolve()
    specs: list[FrameInputSpec] = []
    for index, row in enumerate(_json_rows(source, "frames spec")):
        _reject_unknown_fields(row, _FRAME_FIELDS, label="frames spec", index=index)
        raw_path = row.get("path")
        frame_id = row.get("frame_id")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"frames spec row {index} path must be a non-empty string")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError(
                f"frames spec row {index} frame_id must be a non-empty string"
            )
        timestamp_value = row.get("timestamp")
        timestamp = (
            None
            if timestamp_value is None
            else _number(timestamp_value, label=f"frames spec row {index} timestamp")
        )
        expected_sha256 = row.get("sha256")
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str):
                raise ValueError(f"frames spec row {index} sha256 must be a string")
            try:
                validate_sha256(expected_sha256, f"frames spec row {index} sha256")
            except ContractError as error:
                raise ValueError(str(error)) from error
            expected_sha256 = expected_sha256.lower()
        specs.append(
            FrameInputSpec(
                path=Path(raw_path).expanduser(),
                frame_id=frame_id,
                timestamp=timestamp,
                sha256=expected_sha256,
            )
        )
    _validate_spec_timestamps(specs)
    return tuple(specs)


def _validate_spec_timestamps(specs: Sequence[FrameInputSpec]) -> None:
    timestamps = tuple(spec.timestamp for spec in specs)
    present_count = sum(value is not None for value in timestamps)
    if present_count not in {0, len(timestamps)}:
        raise ValueError("timestamps must be provided for every frame or none")
    if present_count and any(
        current <= previous
        for previous, current in zip(timestamps, timestamps[1:], strict=False)
        if previous is not None and current is not None
    ):
        raise ValueError("timestamps must be strictly increasing")


def _frame_record(
    path: Path,
    *,
    frame_id: str,
    frame_index: int,
    camera_id: str,
    timestamp: float | None,
    expected_sha256: str | None = None,
) -> FrameRecord:
    if not path.is_file():
        raise FileNotFoundError(f"RGB frame is missing: {path}")
    if path.suffix.lower() not in _IMAGE_SUFFIXES:
        raise ValueError(f"unsupported RGB frame suffix: {path}")
    with Image.open(path) as image:
        width, height = image.size
    record = FrameRecord.from_path(
        path,
        frame_id=frame_id,
        frame_index=frame_index,
        camera_id=camera_id,
        width=width,
        height=height,
        timestamp=timestamp,
    )
    if expected_sha256 is not None and record.sha256 != expected_sha256:
        raise ValueError(f"sha256 mismatch for frame {frame_id!r}: {path}")
    return record


def frames_from_directory(
    root: str | Path,
    *,
    camera_id: str,
    fps: float | None = None,
    start_index: int = 0,
    frame_stride: int = 1,
    num_frames: int | None = None,
) -> tuple[FrameRecord, ...]:
    """Create records from an exact window of lexically sorted source images."""

    source = Path(root).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"frames_dir is not a directory: {source}")
    paths = sorted(
        path.resolve()
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError(f"no RGB frames found in {source}")
    if isinstance(start_index, bool) or not isinstance(start_index, int):
        raise TypeError("start_index must be an integer")
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    if isinstance(frame_stride, bool) or not isinstance(frame_stride, int):
        raise TypeError("frame_stride must be an integer")
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    if num_frames is not None:
        if isinstance(num_frames, bool) or not isinstance(num_frames, int):
            raise TypeError("num_frames must be an integer")
        if num_frames < 1:
            raise ValueError("num_frames must be positive")
    resolved_fps: float | None = None
    if fps is not None:
        resolved_fps = _number(fps, label="fps")
        if resolved_fps <= 0.0:
            raise ValueError("fps must be positive")
    selected = tuple(enumerate(paths))[start_index::frame_stride]
    if num_frames is not None:
        if len(selected) < num_frames:
            raise ValueError(
                f"requested {num_frames} frames but only {len(selected)} are "
                "available after sampling"
            )
        selected = selected[:num_frames]
    if not selected:
        raise ValueError("frame sampling selected no RGB frames")
    return tuple(
        _frame_record(
            path,
            frame_id=path.stem,
            frame_index=selected_index,
            camera_id=camera_id,
            timestamp=(None if resolved_fps is None else source_index / resolved_fps),
        )
        for selected_index, (source_index, path) in enumerate(selected)
    )


def frames_from_spec(
    root: str | Path,
    spec_path: str | Path,
    *,
    camera_id: str,
) -> tuple[FrameRecord, ...]:
    """Materialize records in exactly the order declared by a frame spec."""

    base_dir = Path(root).expanduser().resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"frames_dir is not a directory: {base_dir}")
    records = []
    for index, spec in enumerate(load_frame_specs(spec_path)):
        path = spec.path if spec.path.is_absolute() else base_dir / spec.path
        records.append(
            _frame_record(
                path.resolve(),
                frame_id=spec.frame_id,
                frame_index=index,
                camera_id=camera_id,
                timestamp=spec.timestamp,
                expected_sha256=spec.sha256,
            )
        )
    return tuple(records)


def _payload_from_row(
    row: Mapping[str, object], kind: QueryKind, *, index: int
) -> QueryPayload:
    nested = row.get("payload")
    flat_keys = _PAYLOAD_FIELDS.intersection(row)
    if nested is not None:
        if flat_keys:
            raise ValueError(
                f"queries spec row {index} cannot mix payload with flat prompt fields"
            )
        if not isinstance(nested, Mapping):
            raise ValueError(f"queries spec row {index} payload must be an object")
        _reject_unknown_fields(
            nested, _PAYLOAD_FIELDS, label="queries spec payload", index=index
        )
        prompt = nested
    else:
        prompt = row
    provided = _PAYLOAD_FIELDS.intersection(prompt)
    if kind is QueryKind.TEXT:
        unrelated = provided - {"text"}
        if unrelated:
            raise ValueError(
                f"queries spec row {index} text query has unrelated prompt fields: "
                f"{', '.join(sorted(unrelated))}"
            )
    elif kind is QueryKind.BOX:
        box_fields = provided.intersection({"box", "box_xyxy"})
        if len(box_fields) > 1:
            raise ValueError(
                f"queries spec row {index} cannot use both box and box_xyxy"
            )
        unrelated = provided - {"box", "box_xyxy"}
        if unrelated:
            raise ValueError(
                f"queries spec row {index} box query has unrelated prompt fields: "
                f"{', '.join(sorted(unrelated))}"
            )
    else:
        point_fields = provided.intersection({"point", "points_xy"})
        if len(point_fields) > 1:
            raise ValueError(
                f"queries spec row {index} point query cannot provide both "
                "point and points_xy"
            )
        unrelated = provided - {"point", "points_xy", "point_labels"}
        if unrelated:
            raise ValueError(
                f"queries spec row {index} point query has unrelated prompt fields: "
                f"{', '.join(sorted(unrelated))}"
            )
    try:
        if kind is QueryKind.TEXT:
            text = prompt.get("text")
            if not isinstance(text, str):
                raise ValueError("text query requires a string text field")
            return QueryPayload(text=text)
        if kind is QueryKind.BOX:
            box = prompt.get("box_xyxy", prompt.get("box"))
            if not isinstance(box, list | tuple):
                raise ValueError("box query requires box_xyxy with four coordinates")
            return QueryPayload(box_xyxy=tuple(box))
        point = prompt.get("point")
        points = prompt.get("points_xy")
        if point is not None:
            points = [point]
        if not isinstance(points, list | tuple) or not points:
            raise ValueError("point query requires point or non-empty points_xy")
        labels = prompt.get("point_labels")
        if labels is None:
            labels = [1] * len(points)
        if not isinstance(labels, list | tuple):
            raise ValueError("point_labels must be an array")
        return QueryPayload(
            points_xy=tuple(tuple(item) for item in points),
            point_labels=tuple(labels),
        )
    except (ContractError, TypeError) as error:
        raise ValueError(f"queries spec row {index}: {error}") from error


def load_query_specs(
    path: str | Path,
    *,
    default_seed_frame_id: str,
    default_threshold: float = 0.5,
) -> tuple[QueryInputSpec, ...]:
    """Decode a strict typed-query JSON array and resolve shared defaults."""

    source = Path(path).expanduser().resolve()
    specs: list[QueryInputSpec] = []
    for index, row in enumerate(_json_rows(source, "queries spec")):
        _reject_unknown_fields(row, _QUERY_FIELDS, label="queries spec", index=index)
        raw_kind = row.get("kind", row.get("type"))
        if "kind" in row and "type" in row:
            raise ValueError(f"queries spec row {index} cannot use both kind and type")
        if not isinstance(raw_kind, str):
            raise ValueError(
                f"queries spec row {index} has unsupported kind: {raw_kind!r}"
            )
        try:
            kind = QueryKind(raw_kind)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"queries spec row {index} has unsupported kind: {raw_kind!r}"
            ) from error
        seed_frame_id = row.get("seed_frame_id", default_seed_frame_id)
        if not isinstance(seed_frame_id, str):
            raise ValueError(f"queries spec row {index} seed_frame_id must be a string")
        threshold = _number(
            row.get("threshold", default_threshold),
            label=f"queries spec row {index} threshold",
        )
        track_token = row.get("track_token")
        query_id = row.get("query_id")
        if track_token is not None and not isinstance(track_token, str):
            raise ValueError(
                f"queries spec row {index} track_token must be a string or null"
            )
        if query_id is not None and not isinstance(query_id, str):
            raise ValueError(f"queries spec row {index} query_id must be a string")
        specs.append(
            QueryInputSpec(
                kind=kind,
                seed_frame_id=seed_frame_id,
                payload=_payload_from_row(row, kind, index=index),
                threshold=threshold,
                track_token=track_token,
                query_id=query_id,
            )
        )
    return tuple(specs)


def _validate_query_semantics(
    queries: ObjectQueries, sequence: SequenceManifest
) -> None:
    queries.validate_against(sequence)
    tokens = tuple(
        query.track_token for query in queries.queries if query.track_token is not None
    )
    if len(tokens) != len(set(tokens)):
        raise ValueError("non-null track_token values must be unique")
    for query in queries.queries:
        frame = sequence.frame(query.seed_frame_id)
        if query.kind is QueryKind.BOX:
            box = query.payload.box_xyxy
            assert box is not None
            x0, y0, x1, y1 = box
            if x0 < 0.0 or y0 < 0.0 or x1 > frame.width or y1 > frame.height:
                raise ValueError(
                    f"query {query.query_id} box is outside seed frame bounds"
                )
        elif query.kind is QueryKind.POINT:
            if any(
                x < 0.0 or y < 0.0 or x >= frame.width or y >= frame.height
                for x, y in query.payload.points_xy
            ):
                raise ValueError(
                    f"query {query.query_id} point is outside seed frame bounds"
                )


def _legacy_query_spec(
    *,
    seed_frame_id: str,
    threshold: float,
    track_token: str | None,
    text: str | None,
    box: Sequence[float] | None,
    point: Sequence[float] | None,
) -> QueryInputSpec:
    prompt_count = sum(value is not None for value in (text, box, point))
    if prompt_count != 1:
        raise ValueError(
            "exactly one legacy prompt (--text, --box, or --point) is required"
        )
    if text is not None:
        kind, payload = QueryKind.TEXT, QueryPayload(text=text)
    elif box is not None:
        kind = QueryKind.BOX
        payload = QueryPayload(box_xyxy=tuple(box))  # type: ignore[arg-type]
    else:
        assert point is not None
        kind = QueryKind.POINT
        payload = QueryPayload(points_xy=(tuple(point),), point_labels=(1,))  # type: ignore[arg-type]
    return QueryInputSpec(kind, seed_frame_id, payload, threshold, track_token)


def prepare_inputs(
    *,
    frames_dir: str | Path,
    output_dir: str | Path,
    sequence_id: str,
    camera_id: str = "camera_0",
    frames_spec: str | Path | None = None,
    fps: float | None = None,
    start_index: int = 0,
    frame_stride: int = 1,
    num_frames: int | None = None,
    queries_spec: str | Path | None = None,
    seed_frame_id: str | None = None,
    threshold: float = 0.5,
    track_token: str | None = "object_0",
    text: str | None = None,
    box: Sequence[float] | None = None,
    point: Sequence[float] | None = None,
) -> PreparedInputs:
    """Prepare, validate, hash, and persist the two canonical input manifests."""

    sampling_requested = start_index != 0 or frame_stride != 1 or num_frames is not None
    if frames_spec is not None and (fps is not None or sampling_requested):
        raise ValueError(
            "frames_spec cannot be combined with fps or directory sampling options"
        )
    if frames_spec is None:
        frames = frames_from_directory(
            frames_dir,
            camera_id=camera_id,
            fps=fps,
            start_index=start_index,
            frame_stride=frame_stride,
            num_frames=num_frames,
        )
    else:
        frames = frames_from_spec(frames_dir, frames_spec, camera_id=camera_id)
    sequence = SequenceManifest(sequence_id, frames)
    resolved_seed = seed_frame_id or frames[0].frame_id
    legacy_prompts = (text, box, point)
    if queries_spec is not None:
        if any(value is not None for value in legacy_prompts):
            raise ValueError("queries_spec is mutually exclusive with legacy prompts")
        query_specs = load_query_specs(
            queries_spec,
            default_seed_frame_id=resolved_seed,
            default_threshold=threshold,
        )
    else:
        query_specs = (
            _legacy_query_spec(
                seed_frame_id=resolved_seed,
                threshold=threshold,
                track_token=track_token,
                text=text,
                box=box,
                point=point,
            ),
        )
    queries = ObjectQueries(
        sequence.sequence_id,
        tuple(
            ObjectQuery.create(
                camera_id=camera_id,
                seed_frame_id=spec.seed_frame_id,
                kind=spec.kind,
                payload=spec.payload,
                threshold=spec.threshold,
                track_token=spec.track_token,
                query_id=spec.query_id,
            )
            for spec in query_specs
        ),
    )
    _validate_query_semantics(queries, sequence)
    destination = Path(output_dir).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_dir() or any(destination.iterdir()):
            raise ValueError(f"output_dir must be absent or empty: {destination}")
        destination.rmdir()
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.staging-",
            dir=destination.parent,
        )
    )
    try:
        sequence.write_json(staging / "sequence_manifest.json")
        queries.write_json(staging / "object_queries.json")
        staging.replace(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    sequence_path = destination / "sequence_manifest.json"
    queries_path = destination / "object_queries.json"
    return PreparedInputs(sequence, queries, sequence_path, queries_path)


def build_parser(*, prog: str | None = None) -> argparse.ArgumentParser:
    """Create the standalone/package CLI parser while retaining legacy flags."""

    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument("--camera-id", default="camera_0")
    parser.add_argument("--frames-spec", type=Path)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--num-frames", "--max-frames", type=int)
    parser.add_argument("--seed-frame-id")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--track-token", default="object_0")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--queries-spec", type=Path)
    prompt.add_argument("--text")
    prompt.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    prompt.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run input preparation and return a conventional process status."""

    args = build_parser().parse_args(argv)
    prepared = prepare_inputs(
        frames_dir=args.frames_dir,
        output_dir=args.output_dir,
        sequence_id=args.sequence_id,
        camera_id=args.camera_id,
        frames_spec=args.frames_spec,
        fps=args.fps,
        start_index=args.start_index,
        frame_stride=args.frame_stride,
        num_frames=args.num_frames,
        queries_spec=args.queries_spec,
        seed_frame_id=args.seed_frame_id,
        threshold=args.threshold,
        track_token=args.track_token,
        text=args.text,
        box=args.box,
        point=args.point,
    )
    query_summary = (
        f"query={prepared.queries.queries[0].query_id}"
        if len(prepared.queries.queries) == 1
        else f"queries={len(prepared.queries.queries)}"
    )
    print(
        f"prepared sequence={prepared.sequence.sequence_id} "
        f"frames={len(prepared.sequence.frames)} {query_summary} "
        f"output={prepared.sequence_path.parent}"
    )
    return 0


__all__ = [
    "FrameInputSpec",
    "PreparedInputs",
    "QueryInputSpec",
    "build_parser",
    "frames_from_directory",
    "frames_from_spec",
    "load_frame_specs",
    "load_query_specs",
    "main",
    "prepare_inputs",
]
