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

B=Path.cwd().parents[1]
scene=sys.argv[1].split('__')[0]
info=json.loads((B/'round3/seven.json').read_text())['scenes'][scene]
root = B/'round3/runs'/info['run']/'run'
assert sha256_file(root/'full_run_manifest.json')==info['manifest_hash'] and info['signal']=='cam1'
read = lambda rel: json.loads((root/rel).read_text())
seq=read('inputs/sequence_manifest.json')
geo=read('geometry_manifest.json')
tracks=read('track_manifest.json')
tag,profile,trial_spec=sys.argv[1:4]
cfg=load_full_config(profile,Path('../../goal05_20261215/cpu/configs').resolve()).foundation
key=config_hash(cfg)
out=Path(tag)
out.mkdir(exist_ok=False)
print('starting',tag,profile,key,flush=True)
backend=Sam3DObjectCompletionBackend(backend_mapping(cfg.completion,key,option_overrides={'artifact_root':str(root)}))
try:
    for i,spec in enumerate(trial_spec.split(',')):
        track_id,idx,seed=map(int,spec.split('-'))
        t=tracks['tracks'][track_id]
        uid=t['track_uid']
        f=seq['frames'][idx]
        o=t['observations'][idx]
        g=geo['frames'][idx]
        assert f['frame_id']==o['frame_id']==g['frame_id'] and t['track_id']==track_id
        decision=tracks['reference_decisions'][track_id]
        assert decision['track_uid']==uid and any(
            row['frame_id']==f['frame_id'] and row['accepted'] for row in decision['candidates'])
        assert idx//10%2==0 and seed==0
        mask=o['raw_mask']
        coord=g['local_raw']
        c=CompletionCandidate(frame_id=f['frame_id'],frame_index=idx,rgb_path=f['rgb_path'],
            mask_path=mask['path'],pointmap_path=coord['path'],rgb_sha256=f['sha256'],
            mask_sha256=mask['sha256'],pointmap_sha256=coord['sha256'])
        digest=json_sha256(dict(sequence_id=seq['sequence_id'],track_uid=uid,candidates=[c.to_dict()]))
        keys=dict(track_uid=uid,input_hash=digest,config_hash=key,checkpoint_id=cfg.completion.checkpoint_sha256,random_seed=seed)
        req=CompletionRequest(**keys,schema_version=COMPLETION_REQUEST_SCHEMA_VERSION_V2,
            sequence_id=seq['sequence_id'],track_id=track_id,logical_job_key=completion_job_key(**keys),
            candidates=(c,),preferred_reference_frame=f['frame_id'],requires_artifacts=True)
        start=time.monotonic()
        obj=backend.complete(req)
        assert obj.mesh is not None and obj.actual_reference_frame==f['frame_id']
        m=obj.mesh
        file=out/f'{i:02}.ply'
        write_mesh_ply(file,m.vertices,m.faces,m.colors)
        rec=dict(tag=tag,profile=profile,seq=seq['sequence_id'],idx=idx,track_id=track_id,
                 actual_reference_frame=obj.actual_reference_frame,seconds=time.monotonic()-start,
                 transform=obj.transform.to_dict(),checkpoint=cfg.completion.checkpoint_sha256,
                 backend=obj.backend.to_dict(),vertices=len(m.vertices),faces=len(m.faces),
                 mesh=file.name,sha256=sha256_file(file),input=c.to_dict(),**keys)
        atomic_write_json(file.with_suffix('.json'),rec)
        print(i,spec,rec['vertices'],rec['faces'],rec['sha256'][:16],rec['seconds'],flush=True)
finally:
    backend.close()
