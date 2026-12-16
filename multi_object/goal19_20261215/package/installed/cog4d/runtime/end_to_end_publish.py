"""Publication helpers for the unified COG4D runner."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from cog4d.config import config_hash
from cog4d.full_config import FullCog4DConfig, correspondence_config_hash
from cog4d.input_prep import PreparedInputs
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.runtime.end_to_end_models import EndToEndRequest, plain_value
from cog4d.runtime.real_pilot import RealPilotVerificationReport
from cog4d.visualization.models import SceneVideoResult, VisualizationResult


@dataclass(frozen=True, slots=True)
class PublicationResult:
    """Paths and classification created by terminal manifest publication."""

    manifest_path: Path
    classification: str


def artifact_descriptor(path: Path, root: Path) -> dict[str, object]:
    """Describe one root-contained file for an auditable terminal report."""

    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256_file(path),
        "byte_count": path.stat().st_size,
    }


def publish_end_to_end_manifest(
    *,
    schema_version: str,
    root: Path,
    run_root: Path,
    timing_path: Path,
    request: EndToEndRequest,
    config: FullCog4DConfig,
    prepared: PreparedInputs,
    preflight_path: Path,
    pilot: RealPilotVerificationReport,
    pilot_path: Path,
    visualization: VisualizationResult,
    video: SceneVideoResult,
    frame_count: int,
) -> PublicationResult:
    """Write the primary manifest before timing and completion markers."""

    pilot_classification = str(getattr(pilot, "classification", "engineering_smoke"))
    classification = (
        "synthetic_mock"
        if pilot_classification == "synthetic_mock"
        else "engineering_smoke"
    )
    claims = getattr(pilot, "claims", None)
    manifest_path = root / "end_to_end_manifest.json"
    manifest = {
        "schema_version": schema_version,
        "status": "success",
        "classification": classification,
        "pilot_verification_classification": pilot_classification,
        "sequence_id": prepared.sequence.sequence_id,
        "frame_selection": {
            "selected": frame_count,
            "frame_ids": list(prepared.sequence.ordered_frame_ids),
            "start_index": request.start_index,
            "frame_stride": request.frame_stride,
            "requested_frames": request.num_frames,
        },
        "query_count": len(prepared.queries.queries),
        "config": {
            "name": request.config_name,
            "directory": None
            if request.config_dir is None
            else str(request.config_dir),
            "foundation_sha256": config_hash(config.foundation),
            "correspondence_sha256": correspondence_config_hash(config),
            "grounding_sha256": config_hash(config.grounding),
            "composition_sha256": config_hash(config.composition),
            "backend_asset_check_mode": (
                "deferred_to_inference"
                if request.defer_backend_asset_checks
                else "preflight"
            ),
            "visualization_stage": request.visualization_stage,
        },
        "runtime": {
            "python": sys.executable,
            "python_version": sys.version.split()[0],
            "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
            "timing_report": str(timing_path.relative_to(root)),
        },
        "artifacts": {
            "sequence_manifest": artifact_descriptor(prepared.sequence_path, root),
            "object_queries": artifact_descriptor(prepared.queries_path, root),
            "resolved_config": artifact_descriptor(root / "resolved_config.json", root),
            "preflight_report": artifact_descriptor(preflight_path, root),
            "full_run_manifest": artifact_descriptor(
                run_root / "full_run_manifest.json", root
            ),
            "pilot_report": artifact_descriptor(pilot_path, root),
            "visualization_report": artifact_descriptor(
                visualization.report_path, root
            ),
            "video": artifact_descriptor(video.output_path, root),
            "video_sidecar": artifact_descriptor(video.sidecar_path, root),
        },
        "claims": (
            plain_value(claims)
            if claims is not None
            else {"benchmark_validated": False, "quantitative_metrics": False}
        ),
    }
    atomic_write_json(manifest_path, manifest)
    return PublicationResult(
        manifest_path=manifest_path,
        classification=classification,
    )


__all__ = [
    "PublicationResult",
    "artifact_descriptor",
    "publish_end_to_end_manifest",
]
