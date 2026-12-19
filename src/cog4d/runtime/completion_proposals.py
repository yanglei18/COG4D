"""Produce optional, independently seeded meshes alongside a foundation run."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from cog4d.backends import create_backend, managed_backend
from cog4d.backends.base import ObjectCompletionBackend
from cog4d.completion.artifacts import commit_canonical_mesh
from cog4d.completion.pipeline import (
    _validate_runtime_provenance,
    build_completion_request,
    configured_backend,
)
from cog4d.completion.planning import Foundation, Proposal, TrackPlan, plan_completion
from cog4d.config import Cog4DConfig, config_hash
from cog4d.contracts import CompletionStatus
from cog4d.io.artifacts import atomic_write_json
from cog4d.pipeline.v1 import backend_mapping


def _jobs(plans: tuple[TrackPlan, ...]) -> Iterator[tuple[TrackPlan, Proposal]]:
    for track in plans:
        # A quartile winner may already be in the two-view proposal set.
        for job in dict.fromkeys(track.proposals + track.quartiles):
            yield track, job


def generate_meshes(
    foundation: Foundation,
    plans: tuple[TrackPlan, ...],
    config: Cog4DConfig,
    output: Path,
) -> Iterator[dict[str, object]]:
    """Run one completion request per distinct (track, frame, seed)."""
    if not plans:
        return
    digest = config_hash(config)
    cfg = config.completion
    expected = configured_backend(cfg, digest)
    if not expected.checkpoint_id:
        raise ValueError("Missing completion checkpoint identity")
    options = {"artifact_root": str(foundation.loader.root)}
    service = create_backend(
        "completion", cfg.name, backend_mapping(cfg, digest, option_overrides=options)
    )
    with managed_backend(cast(ObjectCompletionBackend, service)) as backend:
        for track, job in _jobs(plans):
            request = build_completion_request(
                sequence_id=foundation.sequence.sequence_id,
                track_id=track.track_id,
                track_uid=track.track_uid,
                candidates=(job.reference,),
                preferred_reference_frame=job.reference.frame_id,
                random_seed=job.seed,
                config_hash=digest,
                checkpoint_id=expected.checkpoint_id,
            )
            result = backend.complete(request)
            if result.status != CompletionStatus.SUCCESS or result.mesh is None:
                raise ValueError(result.diagnostic_message or "Missing completion mesh")
            if (result.track_id, result.track_uid, result.actual_reference_frame) != (
                track.track_id,
                track.track_uid,
                job.reference.frame_id,
            ) or result.backend is None:
                raise ValueError(
                    "Completion result differs from requested track or frame"
                )
            _validate_runtime_provenance(
                result.backend,
                expected,
                allow_dirty_source=cfg.options.get("allow_dirty_source") is True,
            )
            root = output / request.logical_job_key
            root.mkdir(exist_ok=False)
            mesh = commit_canonical_mesh(
                root,
                track_uid=track.track_uid,
                vertices=result.mesh.vertices,
                faces=result.mesh.faces,
                colors=result.mesh.colors,
                min_vertices=config.pipeline.min_mesh_vertices,
                min_faces=config.pipeline.min_mesh_faces,
                metadata={
                    "request": request.to_dict(),
                    "backend": result.backend.to_dict(),
                    "coordinate": result.coordinate.to_dict(),
                    "transform": result.transform.to_dict()
                    if result.transform
                    else None,
                },
            )
            yield {
                "track_uid": track.track_uid,
                "frame_index": job.reference.frame_index,
                "seed": job.seed,
                "key": request.logical_job_key,
                "mesh": (root / mesh["mesh"]["path"]).relative_to(output).as_posix(),
                "sha256": mesh["mesh"]["sha256"],
            }


def run_command(args: argparse.Namespace) -> int:
    from cog4d.cli import load_full_config

    primary = Foundation.read(args.run)
    recovery = Foundation.read(args.recovery) if args.recovery else None
    output: Path = args.output
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    plans = plan_completion(
        primary,
        recovery=recovery,
        quartile_tokens=args.quartile_token,
        seeds=tuple(args.seeds),
    )
    if not plans:
        raise ValueError("No completed track available for proposals")
    selected = {t.track_uid for t in plans}
    report = {
        "sequence_id": primary.sequence.sequence_id,
        "tracks": [asdict(t) for t in plans],
        "excluded_tracks": [
            {"track_uid": t.track_uid, "reason": t.reason_code or "missing_completion"}
            for t in primary.tracks.tracks
            if t.track_uid not in selected
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "plan.json", report)
    count = sum(1 for _ in _jobs(plans))
    if not args.plan_only:
        config = load_full_config(args.config_name, args.config_dir).foundation
        rows: list[dict[str, object]] = []
        for origin, run in (("primary", primary), ("recovery", recovery)):
            if run is None:
                continue
            batch = tuple(t for t in plans if t.source == origin)
            rows.extend(generate_meshes(run, batch, config, output))
        if len(rows) != count:
            raise RuntimeError("Incomplete proposal set")
        atomic_write_json(
            output / "meshes.json",
            {
                "sequence_id": primary.sequence.sequence_id,
                "config_hash": config_hash(config),
                "meshes": rows,
            },
        )
    print(
        json.dumps({"tracks": len(plans), "jobs": count, "plan_only": args.plan_only})
    )
    return 0


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = cast(
        argparse.ArgumentParser,
        subparsers.add_parser(
            "complete-proposals", help="plan or generate additional per-track meshes"
        ),
    )
    parser.add_argument("run", type=Path, help="completed foundation run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, help="fallback run on the same RGB")
    parser.add_argument(
        "--quartile-token",
        action="append",
        default=[],
        help="also sample mask-area maxima for this input track token (repeatable)",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42])
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--config-name", default="full_reproducible_completion")
    parser.add_argument("--config-dir", type=Path)
    parser.set_defaults(handler=run_command)
    return parser
