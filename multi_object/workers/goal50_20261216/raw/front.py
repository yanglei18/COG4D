"""Independent RGB ingestion through native foundation completion only."""
import fcntl
import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

from cog4d.cli import _with_full_output, load_full_config
from cog4d.contracts import ObjectQueries, SequenceManifest
from cog4d.pipeline import v1
from cog4d.io.artifacts import sha256_file as sha, atomic_write_json as write

def read(p):
    return json.loads(p.read_bytes())

def dedup(root):
    # Only compare finished G50 products. No prior predictions enter inference.
    pool = root.parents[4] / ".g50-npy"
    pool.mkdir(exist_ok=True)
    saved = 0
    for p in root.rglob("*.npy"):
        h = sha(p)
        slot = pool / h
        try:
            os.link(p, slot)
        except FileExistsError:
            if sha(slot) != h:
                raise ValueError(slot)
            link = p.with_suffix(".link")
            os.link(slot, link)
            os.replace(link, p)
            saved += p.stat().st_size
    return saved

def run():
    V, scene, inputs, folder, profile = sys.argv[1:]
    V, inputs = Path(V), Path(inputs)
    out = Path.cwd()
    root = out / "run"
    archive = out.parents[1]
    previous = read(V / "seven.json")["scenes"][scene]
    source = V / folder
    cfg = _with_full_output(load_full_config(profile, source / "configs"), root).foundation
    seq = SequenceManifest.read_json(inputs / "sequence_manifest.json")
    queries = ObjectQueries.read_json(inputs / "object_queries.json")
    hashes = [sha(Path(f.rgb_path) if Path(f.rgb_path).is_absolute() else inputs / f.rgb_path) for f in seq.frames]
    assert hashes == previous["input_rgb_hashes"] and cfg.pipeline.random_seed == 0
    meta = dict(stage="foundation_only", scene=scene, seed=cfg.pipeline.random_seed,
                version=folder, profile=profile, start=time.time(), python=sys.version,
                host=platform.node(), packages={k:version(k) for k in ("numpy","torch","scipy")},
                devices=os.environ["CUDA_VISIBLE_DEVICES"], rgb=hashes,
                code={str(p):sha(p) for p in [Path(__file__), Path(__file__).with_name("start.sh"), V/"runtime_env.sh",
                       *sorted((source/"src/cog4d").rglob("*.py")), *sorted((source/"configs").rglob("*.yaml"))]})
    write(out / "started.json", meta)
    print("RGB verified", scene, profile, len(hashes), flush=True)
    v1.run_v1(sequence=seq,queries=queries,config=cfg,output_root=root,input_base_dir=inputs)
    run_manifest = read(root/"run_manifest.json")
    assert run_manifest["verifier"]["success"]
    row = dict(run=out.name,signal="cam1",frames=len(hashes),input_rgb_hashes=hashes,
               geometry_manifest=sha(root/"geometry_manifest.json"),track_manifest=sha(root/"track_manifest.json"),
               sequence_sha=sha(root/"inputs/sequence_manifest.json"),query_sha=sha(root/"inputs/object_queries.json"),
               completion_hash=sha(root/"completion_manifest.json"),n_tracks=run_manifest["counts"]["tracks"])
    assert all(row[k] == previous[k] for k in ("frames","query_sha"))
    meta.update(end=time.time(),foundation_run_manifest=run_manifest,foundation_sha=sha(root/"run_manifest.json"),
                deduplicated_bytes=dedup(root),inputs=row)
    write(root/"full_run_manifest.json",dict(schema_version="g50_foundation_only",**meta))
    row = dict(row,manifest_hash=sha(root/"full_run_manifest.json"))
    with (archive/".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = archive/"seven.json"
        records = read(index) if index.exists() else {"scenes":{}}
        assert scene not in records["scenes"]
        records["scenes"][scene] = row
        write(index,records)
    print("indexed", scene, run_manifest["counts"], flush=True)

if __name__ == "__main__":
    run()
