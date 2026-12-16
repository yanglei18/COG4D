"""Read-only dependency checks and fixed_R assembly. No evaluation inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def checked(path, digest=None):
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"outside run root: {path}")
    if digest:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"digest mismatch: {path}")
    return path


def read(path, digest=None):
    return json.loads(checked(path, digest).read_bytes())


def goal(i):
    return root / f"goal{i:02d}_202612{15 if i < 34 else 16}"


def upstream():
    old = read(goal(35)/"shape/refit.json")
    sources = {(r["s"], r["u"]): r for r in old["rows"] if r["model"] == "history"}
    targets = read(goal(36)/"stages/steps.json")["rows"]
    plan = read(goal(37)/"swap/plan.json")
    guided = read(goal(48)/"guided/lock.json")
    jobs = read(goal(47)/"mesh/lock.json")
    assert len(sources) == len(targets) == len(plan["rows"]) == len(guided["rows"]) == 16
    assert len(jobs["rows"]) == 64
    edges = []
    for i, (target, item, dest) in enumerate(zip(targets, plan["rows"], guided["rows"], strict=True)):
        key = item["s"], item["u"]
        src = sources[key]
        assert key == (target["s"], target["u"]) == (dest["s"], dest["u"])
        assert item["i"] == dest["i"] == i
        assert (src["mesh"], target["mesh"]) == (item["src"], item["anchor"])
        for r in (src, target):
            checked(root/r["path"], r["mesh"])
        checked(goal(37)/"swap"/item["file"], item["mesh"])
        checked(root/dest["path"], dest["src"])
        if i not in (9, 10):
            assert item["mesh"] == dest["src"]
        candidates = {}
        for j in jobs["rows"]:
            if j["i"] != i:
                continue
            assert (j["s"], j["u"], j["anchor"]) == (*key, dest["src"])
            record = root/j["record"]
            raw = read(record, j["record_sha"])
            assert (raw["scene"], raw["track_uid"], raw["sha256"]) == (*key, j["source"])
            assert (raw["idx"], raw["random_seed"]) == (j["idx"], j["random_seed"])
            checked(record.parent/raw["mesh"], j["source"])
            checked(goal(47)/"mesh"/j["file"], j["mesh"])
            candidates[j["name"]] = j["record"]
        assert set(candidates) == {"baseline_0", "baseline_42", "proposal_0", "proposal_42"}
        edges.append(dict(slot=i, scene=key[0], uid=key[1], history=src["path"],
                          anchor=target["path"], matched=dest["path"], candidates=candidates))
    return edges


def assemble(verify, uniform=False):
    import numpy as np
    wheel = checked(next((goal(37)/"package").glob("*.whl")),
                    "ade43f9321ead6b4c4154d2a7788bf3d2919638d61b7ada2ddc7592083c87df3")
    release = checked(next((goal(46)/"release").glob("*.whl")),
                      "74d3d20b1f73197107b8013c249f868b933c74bf690c3984152f50210c1da262")
    api = checked(goal(48)/"candidate/silhouette_center.py",
                  "8d44ec67298dd420ddc30997007aede670da9c9684addb2b459afb30cc22a931")
    sys.path[:0] = [str(wheel), str(api.parent)]
    import cog4d.grounding
    cog4d.grounding.__path__.append(str(release)+"/cog4d/grounding")
    from cog4d.io.mesh import read_ascii_mesh_ply
    from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
    from cog4d.grounding.models import PoseState
    from silhouette_center import smooth_pose_centers
    post = goal(43)/"path"
    files = read(post/"post.json")["files"]
    data = {(s, q["u"]): q for s, h in files.items()
            for q in read(post/f"post_{s}.json", h)["rows"] if q["s"] == s}
    guided = goal(48)/"guided"
    rows = read(goal(46)/"shape/lock.json" if uniform else guided/"lock.json")["rows"]
    assert len(data) == len(rows) == 16 and len(files) == 7
    result = []
    for i, row in enumerate(rows):
        s, u = row["s"], row["u"]
        q = data.pop((s, u))
        assert row["i"] == i and row["src"] == q["mesh"]
        mesh = checked(root/row["path"], row["src"])
        v, f, _ = read_ascii_mesh_ply(mesh)
        x = sample_mesh_surface(v.astype(float), f, 4096, stable_seed(0, u))
        raw = {int(k): PoseState(np.array(p["rotation"]), np.array(p["translation"]))
               for k, p in q["poses"].items()}
        scale, = {p["scale"] for p in q["poses"].values()}
        changed = not uniform and row["choice"] != "uniform"
        fitted = smooth_pose_centers(x, scale, raw, motion_weight=16. if changed else 4.)
        if changed:
            variant = row["variants"][row["choice"]]
            mesh = checked(guided/variant["file"], variant["mesh"])
        poses = {k: dict(p, translation=fitted[int(k)].translation.tolist())
                 for k, p in q["poses"].items()}
        result.append(dict(i=i, s=s, u=u, path=str(mesh.relative_to(root)),
                           mesh=variant["mesh"] if changed else row["src"],
                           choice="fixed_R" if changed else "uniform", poses=poses))
    count = sum(len(r["poses"]) for r in result)
    assert count == 1944
    if uniform:
        return dict(seed=0, rows=[dict(i=r["i"],s=r["s"],u=r["u"],n=len(r["poses"]),
                    translations={k:p["translation"] for k,p in r["poses"].items()}) for r in result])
    if not verify:
        return dict(stage="G43+guided_to_fixed_R", rows=result)
    frozen = read(goal(48)/"candidate/lock.json",
                  "f965ae7ddef9b7571049da5c5746a0f3d33ff547efc855e2c5bed9750ee923b6")
    simple = read(goal(46)/"temporal/simple.json", frozen["simple"])
    delta = 0.
    for r, a, b in zip(result, frozen["rows"], simple["rows"], strict=True):
        assert (r["s"], r["u"], r["choice"]) == (a["s"], a["u"], a["choice"])
        assert r["poses"].keys() == b["translations"].keys()
        fixed = a["variants"].get("fixed_R")
        assert r["mesh"] == (fixed["mesh"] if fixed else a["src"])
        for k, p in r["poses"].items():
            if fixed:
                assert fixed["poses"][k]["rotation"] == p["rotation"]
            t = fixed["poses"][k]["translation"] if fixed else b["translations"][k]
            delta = max(delta, float(np.linalg.norm(np.asarray(t)-p["translation"])))
    assert delta < 1e-10
    return dict(historical_only=True, poses=count, max_translation_error=delta,
                updated=[r["i"] for r in result if r["choice"] == "fixed_R"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["edges", "assemble", "verify", "uniform"])
    args = parser.parse_args()
    if not __debug__:
        parser.error("requires assertions")
    root = args.root.resolve(strict=True)
    json.dump(upstream() if args.mode == "edges" else assemble(args.mode == "verify", args.mode == "uniform"),
              sys.stdout, allow_nan=False, indent=2)
    print()
