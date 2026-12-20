"""Export optional camera-pointmap pose proposals from a completed full run.

Requires the evaluation extra for SciPy. No correspondences or grounded
observations are synthesized. The output is not a replacement full run.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cog4d.grounding import mask_registration
from cog4d.io import safe_artifact_path
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.io.mesh import read_ascii_mesh_ply
from cog4d.runtime.full_verify import verify_full_run
from cog4d.runtime.grounding_replay import _validate_roots


def _motion(poses, indices, center, shared_scale):
    def position(i):
        p = poses[i]
        scale = p.get("scale") or shared_scale
        return np.array(p["translation"]) + scale * np.array(p["rotation"]) @ center

    def stats(values):
        return dict(
            n=len(values),
            median=float(np.median(values)) if values else None,
            p95=float(np.percentile(values, 95)) if values else None,
        )

    x = {i: position(i) for i in indices}
    pairs = sorted(i for i in indices if i - 1 in indices)
    return dict(
        displacement=stats([np.linalg.norm(x[i] - x[i - 1]) for i in pairs]),
        second_difference=stats(
            [
                np.linalg.norm(x[i] - 2 * x[i - 1] + x[i - 2])
                for i in pairs
                if i - 2 in indices
            ]
        ),
    )


def _coverage(original, proposed, frame_count):
    old, new = set(original), set(proposed)
    return dict(
        original=len(old),
        proposed=len(new),
        retained=len(old & new),
        recovered=sorted(new - old),
        lost=sorted(old - new),
        missing=sorted(set(range(frame_count)) - new),
    )


def export(source: Path, output: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    _validate_roots(source, output)
    verified = verify_full_run(source, require_complete=True)
    if not verified.ok:
        raise ValueError(verified.errors)

    def artifact(a):
        p = safe_artifact_path(source, a["path"])
        if sha256_file(p) != a["sha256"]:
            raise ValueError(f"artifact changed: {p}")
        return p

    def read(a):
        return json.loads(artifact(a).read_text())

    manifest = source / "full_run_manifest.json"
    digest = sha256_file(manifest)
    full = json.loads(manifest.read_text())
    foundation = read(full["foundation_run_manifest"])
    split = read(foundation["decomposition_manifest"])
    geometry = read(split["geometry_manifest"])["frames"]
    tracks = {t["track_uid"]: t for t in read(split["track_manifest"])["tracks"]}
    result = dict(
        algorithm="mask_registration_v1",
        sequence_id=full["sequence_id"],
        prediction_sha256=digest,
        registration_sha256=sha256_file(Path(mask_registration.__file__)),
        script_sha256=sha256_file(Path(__file__)),
        frame_count=len(geometry),
        coordinates="world; scale * (rotation @ canonical_vertex) + translation",
        motion="mesh vertex mean, scene units per frame and per frame squared",
        rotation_warning="Near-isotropic meshes retain camera-local identity rotation.",
        tracks={},
    )
    for t in read(full["full_scene_manifest"])["tracks"]:
        uid = t["track_uid"]
        mesh = t["canonical_mesh"]["artifact"]
        vertices = read_ascii_mesh_ply(artifact(mesh))[0].astype(float)
        original = {
            o["frame_index"]: dict(o["pose"], scale=o.get("scale"))
            for o in t["trajectory"]["observations"]
        }
        frames = [np.empty((0, 3)) for _ in geometry]
        for o in tracks[uid]["observations"]:
            i = o["frame_index"]
            g = geometry[i]
            if g["frame_id"] != o["frame_id"] or g["frame_index"] != i:
                raise ValueError("frame identity mismatch")
            if not o.get("owned_mask") or not g.get("local_raw"):
                continue
            mask = np.load(artifact(o["owned_mask"]), allow_pickle=False)
            local = np.load(artifact(g["local_raw"]), mmap_mode="r", allow_pickle=False)
            if mask.dtype != np.bool_ or local.shape != (*mask.shape, 3):
                raise ValueError("incompatible mask and pointmap")
            frames[i] = local[mask].astype(float)

        answer = mask_registration.register_mask_track(vertices, frames)
        poses = {}
        scale = None
        if answer is not None:
            scale, estimates = answer
            for i, p in enumerate(estimates):
                if p is None:
                    continue
                a = np.array(geometry[i]["t_world_from_camera"])
                poses[i] = dict(
                    rotation=(a[:3, :3] @ p.rotation).tolist(),
                    translation=(a[:3, :3] @ p.translation + a[:3, 3]).tolist(),
                    median_error=p.median_error,
                )
        common = set(original) & set(poses)
        center = vertices.mean(0)
        result["tracks"][uid] = dict(
            mesh_sha256=mesh["sha256"],
            scale=scale,
            poses={str(i): p for i, p in poses.items()},
            coverage=_coverage(original, poses, len(geometry)),
            common_motion=dict(
                original=_motion(original, common, center, t["shared_scale"]),
                proposed=_motion(poses, common, center, scale),
            ),
            proposed_motion=_motion(poses, set(poses), center, scale),
        )
    if sha256_file(manifest) != digest:
        raise ValueError("source manifest changed during export")
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "proposals.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    args = parser.parse_args()
    report = export(args.source, args.output)
    print(json.dumps({k: v["coverage"] for k, v in report["tracks"].items()}))


if __name__ == "__main__":
    main()
