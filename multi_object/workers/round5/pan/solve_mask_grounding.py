"""Jointly optimize mask pose priors and existing feature candidates offline.

Install the evaluation extra for SciPy. Writes an independent experiment
report, not a full_run manifest. The original prediction remains read only.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from export_mask_proposals import _coverage, _motion, export

from cog4d.contracts import FullRunManifest, SequenceManifest, TrackManifest
from cog4d.full_config import GroundingConfig
from cog4d.grounding import mask_joint, mask_registration
from cog4d.grounding.models import PoseState
from cog4d.io import safe_artifact_path
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.io.mesh import read_ascii_mesh_ply
from cog4d.runtime.full_verify import verify_full_run
from cog4d.runtime.grounding_replay import _load_hypotheses, _validate_roots
from cog4d.visualization.artifacts import ArtifactLoader


def _pose(row):
    return PoseState(np.asarray(row["rotation"]), np.asarray(row["translation"]))


def solve(source: Path, output: Path, proposals: Path | None = None) -> dict:
    source, output = source.resolve(), output.resolve()
    _validate_roots(source, output)
    if proposals is None:
        proposals = output / "mask" / "proposals.json"
        export(source, proposals.parent)
    else:
        checked = verify_full_run(source, require_complete=True)
        if not checked.ok:
            raise ValueError(checked.errors)
        output.mkdir(parents=True, exist_ok=False)

    loader = ArtifactLoader(source)
    path = loader.root_file("full_run_manifest.json")
    full = FullRunManifest.read_json(path)
    sequence = SequenceManifest.read_json(
        safe_artifact_path(source, "inputs/sequence_manifest.json")
    )
    tracks = TrackManifest.read_json(loader.root_file("track_manifest.json"))
    hypotheses = _load_hypotheses(
        loader=loader, records=full.hypotheses, sequence=sequence, tracks=tracks
    )
    config = GroundingConfig(
        **json.loads(loader.root_file("grounding_manifest.json").read_text())[
            "grounding_config"
        ]
    )
    mask = json.loads(proposals.read_text())
    digest = sha256_file(path)
    if (
        mask["algorithm"] != "mask_registration_v1"
        or mask["prediction_sha256"] != digest
        or mask["registration_sha256"] != sha256_file(Path(mask_registration.__file__))
    ):
        raise ValueError("mask proposals do not match this run and algorithm")
    times = np.array(
        [
            float(f.timestamp) if f.timestamp is not None else float(f.frame_index)
            for f in sequence.frames
        ]
    )
    report = dict(
        algorithm="mask_joint_v1",
        base=digest,
        sequence_id=full.sequence_id,
        code=sha256_file(Path(mask_joint.__file__)),
        script=sha256_file(Path(__file__)),
        mask_sha256=sha256_file(proposals),
        grounding_config=asdict(config),
        tracks={},
    )
    scene = json.loads(loader.root_file("full_scene.json").read_text())
    for item in scene["tracks"]:
        uid = item["track_uid"]
        prior = mask["tracks"][uid]
        mesh = item["canonical_mesh"]["artifact"]
        if mesh["sha256"] != prior["mesh_sha256"]:
            raise ValueError("mesh identity mismatch")
        vertices = read_ascii_mesh_ply(safe_artifact_path(source, mesh["path"]))[
            0
        ].astype(float)
        original = {
            o["frame_index"]: o["pose"] for o in item["trajectory"]["observations"]
        }
        masks = {int(i): v for i, v in prior["poses"].items()}
        hs = hypotheses[item["track_id"]]
        chosen = {}
        history = []
        observed = {
            o.frame_index
            for t in tracks.tracks
            if t.track_uid == uid
            for o in t.observations
        }
        stable = len(original) >= 0.9 * len(observed)
        use_joint = not stable and bool(set(masks) - set(original))
        if use_joint:
            result = mask_joint.solve_mask_joint(
                hs,
                {
                    i: mask_joint.MaskPrior(_pose(v), v["median_error"])
                    for i, v in masks.items()
                },
                {i: _pose(v) for i, v in original.items()},
                prior["scale"],
                vertices,
                times,
                config,
            )
            scale = result.scale
            poses = {
                i: dict(
                    rotation=p.rotation.tolist(), translation=p.translation.tolist()
                )
                for i, p in result.poses.items()
            }
            chosen = result.selected
            history = result.history
            converged = result.converged
            status = "joint"
        else:
            scale = item["shared_scale"]
            poses = original
            converged = None
            status = "original_stable" if stable else "original_no_recovery"
            chosen = {
                h.frame_index: h
                for h in hs
                if any(
                    o["frame_index"] == h.frame_index
                    and o["hypothesis_sha256"] == h.hypothesis_sha256
                    for o in item["trajectory"]["observations"]
                )
            }
            masks = {}
        evidence = {}
        for i in poses:
            h = chosen.get(i)
            evidence[str(i)] = dict(
                mask=i in masks,
                feature=None
                if h is None
                else dict(
                    candidate_index=h.candidate_index,
                    sha256=h.hypothesis_sha256,
                    count=len(h.weights),
                ),
            )
        old_ids = {
            o["frame_index"]: o["selected_candidate_index"]
            for o in item["trajectory"]["observations"]
        }
        common = set(original) & set(masks) & set(poses)
        center = vertices.mean(0)
        report["tracks"][uid] = dict(
            status=status,
            mesh_sha256=mesh["sha256"],
            scale=scale,
            original_scale=item["shared_scale"],
            mask_scale=prior["scale"],
            poses={str(i): p for i, p in poses.items()},
            evidence=evidence,
            candidates=len(hs),
            observations=len(observed),
            eligible=result.eligible_count if use_joint else None,
            changed_candidates=sum(
                h.candidate_index != old_ids[i] for i, h in chosen.items()
            ),
            history=history,
            converged=converged,
            coverage=_coverage(original, poses, len(times)),
            common_motion=dict(
                original=_motion(original, common, center, item["shared_scale"]),
                mask=_motion(masks, common, center, prior["scale"]),
                joint=_motion(poses, common, center, scale),
            ),
            motion=_motion(poses, set(poses), center, scale),
            mask_paired_motion=dict(
                mask=_motion(masks, set(masks), center, prior["scale"]),
                joint=_motion(poses, set(masks), center, scale),
            ),
        )
        print(uid, status, scale, len(poses), flush=True)
    if sha256_file(path) != digest:
        raise ValueError("input manifest changed")
    atomic_write_json(output / "joint.json", report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--output", type=Path, required=True, help="New independent directory"
    )
    p.add_argument("--proposals", type=Path, help="Reuse matching R4 proposals.json")
    args = p.parse_args()
    solve(args.source, args.output, args.proposals)


if __name__ == "__main__":
    main()
