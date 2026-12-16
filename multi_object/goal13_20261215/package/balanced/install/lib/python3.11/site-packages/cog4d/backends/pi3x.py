"""Real Pi3X scene-geometry backend using an isolated source worker."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from cog4d.backends.registry import register_backend
from cog4d.backends.source_runtime import SourceRuntime, run_worker
from cog4d.contracts.geometry import (
    BackendProvenance,
    CoordinateMetadata,
    GeometryFrame,
    GeometrySequence,
    Handedness,
)
from cog4d.contracts.sequence import SequenceManifest

_LOCAL_COORDINATE = CoordinateMetadata(
    space="pi3x_camera_local",
    axes=("x_right", "y_down", "z_forward"),
    handedness=Handedness.RIGHT,
    units="scene_relative",
    glb_vertices="requires_explicit_camera_to_glb_conversion",
    pose_semantics="camera-local Pi3X pointmap",
)
_WORLD_COORDINATE = CoordinateMetadata(
    space="pi3x_sequence_world",
    axes=("x_right", "y_down", "z_forward"),
    handedness=Handedness.RIGHT,
    units="scene_relative",
    glb_vertices="requires_explicit_world_to_glb_conversion",
    pose_semantics="T_world_from_camera predicted by Pi3X",
)


def _options(cfg: Mapping[str, object]) -> Mapping[str, object]:
    value = cfg.get("options", {})
    if not isinstance(value, Mapping):
        raise TypeError("Pi3X backend options must be a mapping")
    return value


def _int_option(options: Mapping[str, object], name: str, default: int) -> int:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Pi3X option {name} must be an integer")
    return value


def _float_option(options: Mapping[str, object], name: str, default: float) -> float:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Pi3X option {name} must be numeric")
    return float(value)


@register_backend("geometry", "pi3x")
class Pi3XSceneGeometryBackend:
    """Translate audited Pi3X outputs into the COG4D geometry contract."""

    _family = "pi3x"
    _entrypoints: tuple[str, ...] = (
        "sam4d_pipeline/pi3x/runner.py",
        "sam4d_pipeline/pi3x/model.py",
        "sam4d_pipeline/pi3x/inputs.py",
    )
    _local = _LOCAL_COORDINATE
    _world = _WORLD_COORDINATE

    def __init__(self, cfg: Mapping[str, object]) -> None:
        if cfg.get("name", self._family) != self._family:
            raise ValueError("Geometry backend name does not match the selected model")
        self._runtime = SourceRuntime.from_config(
            cfg,
            backend_name=self._family,
            required_entrypoints=self._entrypoints,
        )
        self._options = _options(cfg)

    def reconstruct(self, sequence: SequenceManifest) -> GeometrySequence:
        target_size = self._options.get("target_size")
        if target_size is not None:
            if not isinstance(target_size, (list, tuple)) or len(target_size) != 2:
                raise TypeError("Pi3X target_size must be [width, height]")
            target_size = [int(target_size[0]), int(target_size[1])]
        job: dict[str, Any] = {
            "frames": [frame.to_dict() for frame in sequence.frames],
            "target_size": target_size,
            "pixel_limit": _int_option(self._options, "pixel_limit", 255000),
            "confidence_threshold": _float_option(
                self._options, "confidence_threshold", 0.0
            ),
            "head_batch_size": _int_option(self._options, "head_batch_size", 0),
            "chunk_size": _int_option(self._options, "chunk_size", 0),
            "chunk_overlap": _int_option(self._options, "chunk_overlap", 5),
            "chunk_max_points": _int_option(self._options, "chunk_max_points", 20000),
            "devices": self._devices(),
            "keep_chunk_temp": bool(self._options.get("keep_chunk_temp", False)),
            "use_multimodal": bool(self._options.get("use_multimodal", False)),
        }
        if self._family == "pi3":
            job["model_family"] = self._family
        with self._runtime.stage_workspace("geometry") as workspace:
            result = run_worker(
                runtime=self._runtime,
                worker_name="pi3x_worker",
                job=job,
                workspace=workspace,
            )
            if result.get("model_family", "pi3x") != self._family:
                raise RuntimeError("Geometry worker returned the wrong model family")
            rows = list(result.get("frames", []))
            if len(rows) != len(sequence.frames):
                raise RuntimeError(
                    "Pi3X worker returned a different number of frames: "
                    f"{len(rows)} != {len(sequence.frames)}"
                )
            frames = tuple(
                self._load_frame(record, row)
                for record, row in zip(sequence.frames, rows, strict=True)
            )
        return GeometrySequence(
            sequence_id=sequence.sequence_id,
            frames=frames,
            backend=self._provenance(),
        )

    def _devices(self) -> list[str]:
        value = self._options.get("devices")
        if value is None:
            return [self._runtime.device]
        if not isinstance(value, (list, tuple)):
            raise TypeError("Pi3X devices must be a sequence")
        result = [str(item).strip() for item in value]
        if not result or any(not item for item in result):
            raise ValueError("Pi3X devices must contain non-empty device strings")
        return result

    def close(self) -> None:
        """No persistent model is held; every worker exits after one stage."""

    def _load_frame(self, record: Any, row: Any) -> GeometryFrame:
        if not isinstance(row, Mapping):
            raise RuntimeError("Pi3X worker frame row must be an object")
        if str(row.get("frame_id")) != record.frame_id:
            raise RuntimeError("Pi3X worker changed authoritative frame order")
        artifact_path = Path(str(row["artifact_path"]))
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Pi3X worker artifact missing: {artifact_path}")
        with np.load(artifact_path, allow_pickle=False) as payload:
            return GeometryFrame(
                frame_id=record.frame_id,
                frame_index=record.frame_index,
                pointmap=payload["pointmap"],
                confidence=payload["confidence"],
                validity=payload["validity"],
                c2w=payload["c2w"],
                world_points=payload["world_points"],
                coordinate=self._world,
                local_coordinate=self._local,
                raw_confidence=payload["raw_confidence"],
                source_resolution=(record.width, record.height),
                processed_resolution=(record.width, record.height),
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


@register_backend("geometry", "pi3")
class Pi3SceneGeometryBackend(Pi3XSceneGeometryBackend):
    """Run the original RGB-only Pi3 with its own checkpoint and provenance."""

    _family = "pi3"
    _entrypoints = (*Pi3XSceneGeometryBackend._entrypoints, "Pi3/pi3/models/pi3.py")
    _local = replace(
        _LOCAL_COORDINATE,
        space="pi3_camera_local",
        pose_semantics="camera-local Pi3 pointmap",
    )
    _world = replace(
        _WORLD_COORDINATE,
        space="pi3_sequence_world",
        pose_semantics="T_world_from_camera predicted by Pi3",
    )
