import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from visible import fit_visible_axes
from cog4d.completion.consensus import select_by_track
from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.io.artifacts import sha256_file as sha
from cog4d.io.mesh import read_ascii_ply_vertices, read_ascii_mesh_ply, write_mesh_ply

def checked(meta):
    p=root/meta["path"]
    assert sha(p)==meta["sha256"]
    return p

def read(name):
    return json.loads((root/name).read_text())

out={}
for label,path in [('book','round3/runs/multi_obj_ball_v1/run'),('bottle','round5/shape/bottle/run')]:
    root=Path('../../',path).resolve()
    manifest=read('track_manifest.json')
    t=manifest['tracks'][0]
    assert t['semantic_label']==label
    uid=t['track_uid']
    ref=int(next(q for q in read('completion_manifest.json')['objects'] if q['track_uid']==uid)['actual_reference_frame'])
    geom=read('geometry_manifest.json')['frames']
    row=next(q for q in read('grounding_manifest.json')['tracks'] if q['track_uid']==uid)
    g=read(checked(row['grounded_track']))
    poses={a['frame_index']:a['pose'] for a in g['trajectory']['observations']}
    mesh=checked(g['canonical_mesh']['artifact'])
    v,f,c=read_ascii_mesh_ply(mesh)
    train,valid={},{}
    for o in t['observations']:
        i=o['frame_index']
        if i not in poses:continue
        if label=='book':
            x,_=read_ascii_ply_vertices(checked(o['owned_world_partial']))
        else:
            assert not o['owned_world_partial']['point_count'] and o['frame_id']==geom[i]['frame_id']
            mask=np.load(checked(o['matching_support']),allow_pickle=False)
            x=np.load(checked(geom[i]['world_raw']),allow_pickle=False,mmap_mode='r')[mask]
        if len(x)<32:continue
        p=poses[i]
        data=train if i//10%2==ref//10%2 else valid
        raw=x[np.linspace(0,len(x)-1,min(512,len(x)),dtype=int)]
        data[i]=(raw-p['translation'])@np.asarray(p['rotation'])/g['shared_scale']
    assert len(train)>=10 and len(valid)>=5 and ref not in valid
    sample=lambda a:sample_mesh_surface(a,f,32768,stable_seed(0,uid))
    surface=sample(v)
    factors=fit_visible_axes(surface,train)
    target=Path(label+'.ply')
    write_mesh_ply(target,(v*factors).astype('f4'),f,c)
    new=sample(read_ascii_mesh_ply(target)[0])
    gate=select_by_track(dict(base=surface,candidate=new),valid,anchor='base')
    out[label]=dict(root=str(root),sha=sha(root/'full_run_manifest.json'),uid=uid,ref=ref,train=sorted(train),valid=sorted(valid),factors=factors.tolist(),base=sha(mesh),candidate=sha(target),gate=asdict(gate))
    print(label,ref,factors,gate,flush=True)
with open('decision.json','x') as stream:json.dump(out,stream,indent=2,allow_nan=False)
