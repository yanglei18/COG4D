"""Replay fixed RGB, SAM and Pi3X inputs without reading evaluation data."""
import json, sys, time
from pathlib import Path
import numpy as np
from cog4d.cli import load_full_config
from cog4d.config import config_hash
from cog4d.backends.sam3d import Sam3DObjectCompletionBackend
from cog4d.pipeline.v1 import backend_mapping
from cog4d.contracts import CompletionRequest, completion_job_key, json_sha256
from cog4d.contracts.completion import CompletionCandidate, COMPLETION_REQUEST_SCHEMA_VERSION_V2
from cog4d.io.artifacts import sha256_file, atomic_write_json
from cog4d.io.mesh import write_mesh_ply

root=Path.cwd().parents[1]
tag,profile,trial_spec=sys.argv[1:4]
cfg=load_full_config(profile,root/'goal13_20261215/package/balanced/install/share/cog4d/configs').foundation
assert cfg.completion.options.get('reproducible_inference')
plan=json.load(open('plan.json'))
jobs=[(t,k) for t in plan if t['slot']==int(trial_spec) for k in t['jobs']]
assert jobs
key=config_hash(cfg)
out=Path(tag)
out.mkdir(exist_ok=False)
print('starting',tag,profile,key,flush=True)
backend=Sam3DObjectCompletionBackend(backend_mapping(cfg.completion,key,option_overrides={'artifact_root':str(root)}))
try:
    for i,(t,spec) in enumerate(jobs):
        track_id,idx,seed=t['track_id'],spec['idx'],spec['seed']
        uid=t['uid']
        c=CompletionCandidate(frame_index=idx,**{k:v for k,v in spec.items() if k not in ('idx','seed')})
        digest=json_sha256(dict(sequence_id=t['seq'],track_uid=uid,candidates=[c.to_dict()]))
        keys=dict(track_uid=uid,input_hash=digest,config_hash=key,checkpoint_id=cfg.completion.checkpoint_sha256,random_seed=seed)
        req=CompletionRequest(**keys,schema_version=COMPLETION_REQUEST_SCHEMA_VERSION_V2,
            sequence_id=t['seq'],track_id=track_id,logical_job_key=completion_job_key(**keys),
            candidates=(c,),preferred_reference_frame=spec['frame_id'],requires_artifacts=True)
        start=time.monotonic()
        obj=backend.complete(req)
        assert obj.mesh is not None and obj.actual_reference_frame==spec['frame_id']
        m=obj.mesh
        file=out/f'{i:02}.ply'
        write_mesh_ply(file,m.vertices,m.faces,m.colors)
        rec=dict(scene=t['scene'],index=t['index'],plan_sha=sha256_file(Path('plan.json')),tag=tag,profile=profile,seq=t['seq'],idx=idx,track_id=track_id,
                 actual_reference_frame=obj.actual_reference_frame,seconds=time.monotonic()-start,
                 transform=obj.transform.to_dict(),checkpoint=cfg.completion.checkpoint_sha256,
                 backend=obj.backend.to_dict(),vertices=len(m.vertices),faces=len(m.faces),
                 mesh=file.name,sha256=sha256_file(file),input=c.to_dict(),**keys)
        atomic_write_json(file.with_suffix('.json'),rec)
        print(i,t['scene'],uid,idx,seed,rec['vertices'],rec['faces'],rec['sha256'][:16],rec['seconds'],flush=True)
finally:
    backend.close()
