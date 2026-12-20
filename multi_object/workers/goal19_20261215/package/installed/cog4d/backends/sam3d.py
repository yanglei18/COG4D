"""Real SAM3D track-level object-completion backend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from cog4d.backends.registry import register_backend
from cog4d.backends.sam3d_cache import Sam3DCompletionCache, model_python_paths
from cog4d.backends.sam3d_service import Sam3DServiceClient
from cog4d.backends.source_runtime import SourceRuntime, run_worker
from cog4d.contracts.completion import (
    CanonicalMeshPayload,
    CanonicalObjectPayload,
    CompletionRequest,
    CompletionStatus,
    CompletionTransform,
)
from cog4d.contracts.geometry import (
    BackendProvenance,
    CoordinateMetadata,
    Handedness,
)
from cog4d.contracts.pose_initialization import (
    PoseCueStatus,
    PoseInitializationOutcome,
    PoseInitializationPayload,
    PoseInitializationRequest,
)
from cog4d.io.artifacts import sha256_file


def _options(cfg: Mapping[str, object]) -> Mapping[str, object]:
    value = cfg.get("options", {})
    if not isinstance(value, Mapping):
        raise TypeError("SAM3D backend options must be a mapping")
    return value


def _int_option(options: Mapping[str, object], name: str, default: int) -> int:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"SAM3D option {name} must be an integer")
    return value


def _validate_worker_seed(
    result: Mapping[str, Any], requested_seed: int | None, reproducible: bool = False
) -> None:
    """Require seeded requests to acknowledge the seed used by inference."""

    if reproducible and result.get("reproducible_inference") is not True:
        raise RuntimeError("SAM3D worker did not acknowledge reproducible inference")
    if requested_seed is None and not reproducible:
        return  # Legacy requests predate explicit seed provenance.
    actual = result.get("random_seed")
    if (
        isinstance(actual, bool)
        or not isinstance(actual, int)
        or actual != (42 if requested_seed is None else requested_seed)
    ):
        raise RuntimeError("SAM3D worker omitted or changed the requested random seed")


@register_backend("completion", "sam3d")
class Sam3DObjectCompletionBackend:
    """Generate one prior-completed canonical mesh for one logical track."""

    def __init__(self, cfg: Mapping[str, object]) -> None:
        self._runtime = SourceRuntime.from_config(
            cfg,
            backend_name="sam3d",
            required_entrypoints=(
                "sam4d_pipeline/sam3d/utils.py",
                "sam4d_pipeline/mesh/colors.py",
                "sam4d_pipeline/pipeline/mesh_quality.py",
            ),
        )
        self._options = _options(cfg)
        reproducible = self._options.get("reproducible_inference", False)
        if not isinstance(reproducible, bool):
            raise TypeError("SAM3D option reproducible_inference must be boolean")
        self._reproducible = reproducible
        if reproducible:
            # Set before the interpreter or CUDA starts, in this worker only.
            env = dict(self._runtime.environment)
            env.update(PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
            self._runtime = replace(self._runtime, environment=MappingProxyType(env))
        raw_root = self._options.get("artifact_root")
        self._artifact_root = (
            None if raw_root is None else Path(str(raw_root)).expanduser().resolve()
        )
        if self._artifact_root is not None and not self._artifact_root.is_dir():
            raise FileNotFoundError(
                f"SAM3D artifact_root is not a directory: {self._artifact_root}"
            )
        preload_model = self._options.get("preload_model", False)
        if not isinstance(preload_model, bool):
            raise TypeError("SAM3D option preload_model must be boolean")
        cache_dir = self._options.get("completion_cache_dir")
        self._cache = (
            Sam3DCompletionCache(
                self._runtime,
                cache_dir,
                self._options.get("completion_cache_model_root"),
                self._artifact_root,
                preload_model,
            )
            if cache_dir is not None
            else None
        )
        self._service = (
            Sam3DServiceClient(self._runtime, reproducible_inference=reproducible)
            if preload_model
            else None
        )
        if self._service is not None and self._cache is None:
            self._service.start()

    def complete(self, request: CompletionRequest) -> CanonicalObjectPayload:
        request.validate_artifact_inputs()
        candidates = [
            self._candidate_row(candidate) for candidate in request.candidates
        ]
        job: dict[str, Any] = {
            "track_id": request.track_id,
            "track_uid": request.track_uid,
            "reproducible_inference": self._reproducible,
            "random_seed": 42 if request.random_seed is None else request.random_seed,
            "candidates": candidates,
            "stage1_inference_steps": self._options.get("stage1_inference_steps"),
            "with_layout_postprocess": bool(
                self._options.get("with_layout_postprocess", True)
            ),
            "max_points": _int_option(self._options, "max_points", 20000),
        }

        def compute(workspace: Path) -> Mapping[str, Any]:
            if self._service is not None:
                return self._service.run(job)
            return run_worker(
                runtime=self._runtime,
                worker_name="sam3d_worker",
                job=job,
                workspace=workspace,
            )

        if self._cache is not None:
            return self._cache.complete(request, job, compute, self._load_result)
        if self._service is not None:
            return self._load_result(request, self._service.run(job))
        with self._runtime.stage_workspace("completion") as workspace:
            return self._load_result(request, compute(workspace))

    def initialize_poses(
        self,
        request: PoseInitializationRequest,
    ) -> PoseInitializationPayload:
        """Run SAM3D Stage-1 for ordered observations without exposing scale."""

        candidates = [
            self._candidate_row(candidate) for candidate in request.candidates
        ]
        job: dict[str, Any] = {
            "job_kind": "pose_initialization",
            "track_id": request.track_id,
            "track_uid": request.track_uid,
            "reproducible_inference": self._reproducible,
            "random_seed": 42 if request.random_seed is None else request.random_seed,
            "candidates": candidates,
            "stage1_inference_steps": request.stage1_inference_steps,
        }
        if self._service is not None:
            result = self._service.run(job)
        else:
            with self._runtime.stage_workspace("pose_initialization") as workspace:
                result = run_worker(
                    runtime=self._runtime,
                    worker_name="sam3d_worker",
                    job=job,
                    workspace=workspace,
                )
        return self._load_pose_result(request, result)

    def close(self) -> None:
        """Stop the optional preloaded worker and release its GPU memory."""

        if self._service is not None:
            self._service.close()

    def _candidate_row(self, candidate: Any) -> dict[str, Any]:
        row: dict[str, Any] = dict(candidate.to_dict())
        for name in ("rgb", "mask", "pointmap"):
            raw_path = getattr(candidate, f"{name}_path")
            expected_sha256 = getattr(candidate, f"{name}_sha256")
            if raw_path is None or expected_sha256 is None:
                raise RuntimeError(
                    f"SAM3D candidate {candidate.frame_id} lacks {name} artifact"
                )
            path = self._resolve_artifact(raw_path)
            actual_sha256 = sha256_file(path)
            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    f"SAM3D {name} artifact hash mismatch for "
                    f"frame {candidate.frame_id}"
                )
            row[f"{name}_path"] = str(path)
        return row

    def _resolve_artifact(self, value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            if self._artifact_root is None:
                raise RuntimeError(
                    "SAM3D received relative completion artifacts but "
                    "backend.options.artifact_root is not configured"
                )
            path = self._artifact_root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SAM3D completion artifact missing: {path}")
        return path

    def _load_result(
        self,
        request: CompletionRequest,
        result: Mapping[str, Any],
    ) -> CanonicalObjectPayload:
        _validate_worker_seed(result, request.random_seed, self._reproducible)
        if (
            int(result.get("track_id", -1)) != request.track_id
            or str(result.get("track_uid")) != request.track_uid
        ):
            raise RuntimeError("SAM3D worker changed the completion track identity")
        artifact_path = Path(str(result["artifact_path"]))
        if not artifact_path.is_file():
            raise FileNotFoundError(f"SAM3D worker artifact missing: {artifact_path}")
        with np.load(artifact_path, allow_pickle=False) as artifact:
            mesh = CanonicalMeshPayload(
                vertices=artifact["vertices"],
                faces=artifact["faces"],
                colors=artifact["colors"],
            )
            scale = np.asarray(artifact["scale"]).reshape(3)
            translation = np.asarray(artifact["translation"]).reshape(3)
            transform = CompletionTransform(
                scale=(float(scale[0]), float(scale[1]), float(scale[2])),
                rotation=artifact["rotation"],
                translation=(
                    float(translation[0]),
                    float(translation[1]),
                    float(translation[2]),
                ),
            )
        glb_vertices = bool(result.get("glb_vertices", False))
        coordinate = CoordinateMetadata(
            space="sam3d_canonical_object",
            axes=("x_right", "y_up", "z_forward")
            if glb_vertices
            else ("x_right", "y_forward", "z_up"),
            handedness=Handedness.RIGHT,
            units="canonical",
            glb_vertices="stored_as_declared",
            pose_semantics="SAM3D completion metadata; not scene grounding",
            conversion_version=(
                "sam3d_glb_y_up_v1" if glb_vertices else "sam3d_raw_z_up_v1"
            ),
        )
        return CanonicalObjectPayload(
            track_id=request.track_id,
            track_uid=request.track_uid,
            status=CompletionStatus.SUCCESS,
            mesh=mesh,
            actual_reference_frame=str(result["actual_reference_frame"]),
            coordinate=coordinate,
            transform=transform,
            backend=self._provenance(result),
        )

    def _load_pose_result(
        self,
        request: PoseInitializationRequest,
        result: Mapping[str, Any],
    ) -> PoseInitializationPayload:
        _validate_worker_seed(result, request.random_seed, self._reproducible)
        if (
            int(result.get("track_id", -1)) != request.track_id
            or str(result.get("track_uid")) != request.track_uid
        ):
            raise RuntimeError("SAM3D worker changed the pose track identity")
        raw_outcomes = result.get("outcomes")
        if not isinstance(raw_outcomes, list):
            raise RuntimeError("SAM3D pose worker omitted ordered outcomes")
        if "scale" in result or any(
            isinstance(item, Mapping) and "scale" in item for item in raw_outcomes
        ):
            raise RuntimeError("SAM3D pose worker must not expose scale")
        outcomes: list[PoseInitializationOutcome] = []
        for row in raw_outcomes:
            if not isinstance(row, Mapping):
                raise RuntimeError("SAM3D pose outcome must be a mapping")
            status = PoseCueStatus(str(row.get("status")))
            outcomes.append(
                PoseInitializationOutcome(
                    frame_id=str(row.get("frame_id", "")),
                    frame_index=int(row.get("frame_index", -1)),
                    timestamp_seconds=float(row.get("timestamp_seconds", -1.0)),
                    status=status,
                    rotation_camera=(
                        None if status is PoseCueStatus.FAILED else row.get("rotation")
                    ),
                    translation_camera=(
                        None
                        if status is PoseCueStatus.FAILED
                        else row.get("translation")
                    ),
                    diagnostic_message=(
                        None
                        if status is PoseCueStatus.SUCCESS
                        else str(row.get("diagnostic_message") or "unknown failure")
                    ),
                )
            )
        expected = tuple(
            (item.frame_index, item.frame_id) for item in request.candidates
        )
        actual = tuple((item.frame_index, item.frame_id) for item in outcomes)
        if actual != expected:
            raise RuntimeError("SAM3D pose worker changed candidate order or identity")
        return PoseInitializationPayload(
            track_id=request.track_id,
            track_uid=request.track_uid,
            outcomes=tuple(outcomes),
            backend=replace(
                self._provenance(result),
                config_hash=request.config_hash,
            ),
        )

    def _provenance(self, result: Mapping[str, Any]) -> BackendProvenance:
        runtime = self._runtime
        raw_worker = result.get("runtime_provenance")
        if not isinstance(raw_worker, Mapping):
            raise RuntimeError("SAM3D worker omitted runtime provenance")
        module_path = Path(
            str(raw_worker.get("resolved_inference_module_path", ""))
        ).expanduser()
        module_sha256 = str(raw_worker.get("resolved_inference_module_sha256", ""))
        worker_executable = Path(
            str(raw_worker.get("worker_executable", ""))
        ).expanduser()
        worker_python_version = str(raw_worker.get("worker_python_version", ""))
        if not module_path.is_file():
            raise RuntimeError(
                f"SAM3D resolved inference module is not a file: {module_path}"
            )
        module_path = module_path.resolve()
        if not any(
            module_path.is_relative_to(python_path)
            for python_path in runtime.python_paths
        ):
            raise RuntimeError(
                "SAM3D resolved inference module lies outside declared Python paths: "
                f"{module_path}"
            )
        if sha256_file(module_path) != module_sha256:
            raise RuntimeError(
                "SAM3D resolved inference module hash changed across worker boundary"
            )
        if worker_executable.resolve() != runtime.python_executable:
            raise RuntimeError(
                "SAM3D worker executable differs from the declared executable: "
                f"{worker_executable}"
            )
        if not worker_python_version:
            raise RuntimeError("SAM3D worker omitted its Python version")
        raw_actual_python_paths = raw_worker.get("actual_python_paths", ())
        if not isinstance(raw_actual_python_paths, list | tuple):
            raise RuntimeError("SAM3D worker actual_python_paths must be a sequence")
        actual_python_paths = tuple(
            str(Path(str(path)).expanduser().resolve())
            for path in raw_actual_python_paths
            if str(path).strip()
        )
        actual_conda_prefix_raw = raw_worker.get("actual_conda_prefix")
        actual_conda_prefix = (
            None
            if actual_conda_prefix_raw is None
            else str(Path(str(actual_conda_prefix_raw)).expanduser().resolve())
        )
        declared_conda_prefix_raw = runtime.environment.get("CONDA_PREFIX")
        declared_conda_prefix = (
            None
            if declared_conda_prefix_raw is None
            else str(Path(declared_conda_prefix_raw).expanduser().resolve())
        )
        if (
            declared_conda_prefix is not None
            and actual_conda_prefix != declared_conda_prefix
        ):
            raise RuntimeError(
                "SAM3D worker CONDA_PREFIX differs from the declared environment: "
                f"{actual_conda_prefix!r}"
            )
        declared_python_paths = tuple(str(path) for path in runtime.python_paths)
        if self._cache is not None:
            # Keep the original worker paths in its receipt. Mixed cache hits
            # and fresh tracks must agree on the stable model import paths.
            declared_python_paths = model_python_paths(declared_python_paths)
            actual_python_paths = model_python_paths(actual_python_paths)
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
            resolved_inference_module_path=str(module_path),
            resolved_inference_module_sha256=module_sha256,
            worker_executable=str(worker_executable.resolve()),
            worker_python_version=worker_python_version,
            declared_python_paths=declared_python_paths,
            declared_conda_prefix=declared_conda_prefix,
            actual_python_paths=actual_python_paths,
            actual_conda_prefix=actual_conda_prefix,
        )
