"""Real SAM3 video-tracking backend using an isolated source worker."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cog4d.backends.registry import register_backend
from cog4d.backends.source_runtime import SourceRuntime, run_worker
from cog4d.contracts.geometry import BackendProvenance
from cog4d.contracts.sequence import (
    ObjectQueries,
    QueryKind,
    SequenceManifest,
    persistent_track_uid,
)
from cog4d.contracts.tracks import (
    ObjectTrack,
    TrackObservation,
    TrackSet,
)


def _options(cfg: Mapping[str, object]) -> Mapping[str, object]:
    value = cfg.get("options", {})
    if not isinstance(value, Mapping):
        raise TypeError("SAM3 backend options must be a mapping")
    return value


def _int_option(options: Mapping[str, object], name: str, default: int) -> int:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"SAM3 option {name} must be an integer")
    return value


def _float_option(options: Mapping[str, object], name: str, default: float) -> float:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"SAM3 option {name} must be numeric")
    return float(value)


def _bool_option(options: Mapping[str, object], name: str, default: bool) -> bool:
    value = options.get(name, default)
    if not isinstance(value, bool):
        raise TypeError(f"SAM3 option {name} must be a boolean")
    return value


def _bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    )


@register_backend("tracking", "sam3")
class Sam3VideoTrackerBackend:
    """Run SAM3 once per query and normalize native identities into stable tracks."""

    def __init__(self, cfg: Mapping[str, object]) -> None:
        self._runtime = SourceRuntime.from_config(
            cfg,
            backend_name="sam3",
            required_entrypoints=("sam4d_pipeline/sam3/tracker.py",),
        )
        self._options = _options(cfg)

    def track(
        self,
        sequence: SequenceManifest,
        queries: ObjectQueries,
    ) -> TrackSet:
        queries.validate_against(sequence)
        raw_gpu_ids = self._options.get("gpu_ids")
        if raw_gpu_ids is not None and not isinstance(raw_gpu_ids, (list, tuple)):
            raise TypeError("SAM3 gpu_ids must be a sequence")
        job: dict[str, Any] = {
            "frames": [frame.to_dict() for frame in sequence.frames],
            "queries": [query.to_dict() for query in queries.queries],
            "query_coordinates": str(self._options.get("query_coordinates", "pixels")),
            "confidence_threshold": _float_option(
                self._options, "confidence_threshold", 0.0
            ),
            "min_area": _int_option(self._options, "min_area", 0),
            "box_max_frame_num_to_track": _int_option(
                self._options, "box_max_frame_num_to_track", 0
            ),
            "point_prompt_cache_warmup": _bool_option(
                self._options, "point_prompt_cache_warmup", True
            ),
            "gpu_ids": (
                None if raw_gpu_ids is None else [int(item) for item in raw_gpu_ids]
            ),
        }
        with self._runtime.stage_workspace("tracking") as workspace:
            result = run_worker(
                runtime=self._runtime,
                worker_name="sam3_worker",
                job=job,
                workspace=workspace,
            )
            raw_tracks = list(result.get("tracks", []))
            tracks = self._load_tracks(sequence, queries, raw_tracks)
        return TrackSet(
            sequence_id=sequence.sequence_id,
            tracks=tracks,
            backend=self._provenance(),
        )

    def close(self) -> None:
        """No persistent predictor is held outside the subprocess stage."""

    def _load_tracks(
        self,
        sequence: SequenceManifest,
        queries: ObjectQueries,
        raw_tracks: list[Any],
    ) -> tuple[ObjectTrack, ...]:
        query_by_id = {query.query_id: query for query in queries.queries}
        prepared: list[tuple[str, Mapping[str, Any]]] = []
        for row in raw_tracks:
            if not isinstance(row, Mapping):
                raise RuntimeError("SAM3 worker track row must be an object")
            query_id = str(row.get("query_id"))
            if query_id not in query_by_id:
                raise RuntimeError(f"SAM3 worker returned unknown query: {query_id}")
            query = query_by_id[query_id]
            native_id = str(row.get("native_object_id"))
            uid = persistent_track_uid(
                camera_id=query.camera_id,
                query_id=query.query_id,
                # Text queries may discover several native instances. Their
                # identities must remain distinct even when the authoring query
                # carries one shared semantic token.
                track_token=(
                    None if query.kind is QueryKind.TEXT else query.track_token
                ),
                native_object_id=native_id,
            )
            prepared.append((uid, row))

        tracks: list[ObjectTrack] = []
        ordered = sorted(prepared, key=lambda item: item[0])
        for track_id, (uid, row) in enumerate(ordered):
            query = query_by_id[str(row["query_id"])]
            native_object_id = str(row["native_object_id"])
            observations = tuple(
                self._load_observation(
                    sequence,
                    observation,
                    native_object_id=native_object_id,
                )
                for observation in sorted(
                    list(row.get("observations", [])),
                    key=lambda item: int(item["frame_index"]),
                )
            )
            tracks.append(
                ObjectTrack(
                    track_id=track_id,
                    track_uid=uid,
                    query_id=query.query_id,
                    camera_id=query.camera_id,
                    observations=observations,
                    semantic_label=str(row.get("semantic_label") or "") or None,
                    track_token=query.track_token,
                )
            )
        return tuple(tracks)

    def _load_observation(
        self,
        sequence: SequenceManifest,
        row: Mapping[str, Any],
        *,
        native_object_id: str,
    ) -> TrackObservation:
        frame_id = str(row["frame_id"])
        frame = sequence.frame(frame_id)
        if int(row["frame_index"]) != frame.frame_index:
            raise RuntimeError("SAM3 worker frame index differs from manifest")
        mask_path = Path(str(row["mask_path"]))
        if not mask_path.is_file():
            raise FileNotFoundError(f"SAM3 mask artifact missing: {mask_path}")
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        if mask.shape != (frame.height, frame.width):
            raise RuntimeError(
                f"SAM3 mask shape {mask.shape} differs from frame "
                f"{(frame.height, frame.width)}"
            )
        raw_bbox = row.get("bbox_xyxy")
        bbox = (
            (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
            if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4
            else _bbox(mask)
        )
        return TrackObservation(
            frame_id=frame_id,
            frame_index=frame.frame_index,
            mask=mask,
            score=float(row.get("score", 1.0)),
            bbox_xyxy=bbox,
            native_object_id=native_object_id,
        )

    def _provenance(self) -> BackendProvenance:
        runtime = self._runtime
        return BackendProvenance(
            name=runtime.backend_name,
            source_commit=runtime.source_commit,
            source_dirty=runtime.source_dirty,
            source_fingerprint_sha256=runtime.source_fingerprint_sha256,
            source_fingerprint_algorithm=runtime.source_fingerprint_algorithm,
            checkpoint_id=(
                runtime.checkpoint_sha256
                or runtime.source_commit
                or runtime.backend_name
            ),
            checkpoint_sha256=runtime.checkpoint_sha256,
            config_hash=runtime.config_hash,
            device=runtime.device,
            dtype=runtime.dtype,
        )
