"""Freeze book candidates using only cached RGB/SAM/Pi3X and the R6 mesh."""
import json,sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
from cog4d.io.artifacts import sha256_file as sha
from cog4d.io.mesh import read_ascii_mesh_ply,read_ascii_ply_vertices,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
from cog4d.completion.consensus import select_by_track
from cog4d.correspondence.placement import completion_cue_to_scene_placement
from cog4d.contracts import CompletionTransform,CoordinateMetadata
from multiview import align_principal_frames
old=Path('../../round6/shape').resolve()
sys.path.insert(0,str(old))
from visible import fit_visible_axes
root=Path('../../round3/runs/multi_obj_ball_v1/run').resolve()
def read(p):return json.loads(p.read_text())
def checked(meta):
    p=root/meta['path']
    assert sha(p)==meta['sha256']
    return p
assert sha(old/'decision.json')=='bb4e0b3c6724e1024e6b77e3d1b4d3be458b539929eaaad23dc29c16f5308023'
d=read(old/'decision.json')['book']
uid=d['uid']
assert sha(root/'full_run_manifest.json')==d['sha']
tr=read(root/'track_manifest.json')['tracks'][0]
assert tr['track_uid']==uid
g=read(checked(next(r for r in read(root/'grounding_manifest.json')['tracks'] if r['track_uid']==uid)['grounded_track']))
geo=read(root/'geometry_manifest.json')['frames']
seq=read(root/'inputs/sequence_manifest.json')['frames']
obj=next(r for r in read(root/'completion_manifest.json')['objects'] if r['track_uid']==uid)
poses={o['frame_index']:o['pose'] for o in g['trajectory']['observations']}
train,valid={},{}
for o in tr['observations']:
    i=o['frame_index']
    if i not in poses:continue
    raw,_=read_ascii_ply_vertices(checked(o['owned_world_partial']))
    if len(raw)<32:continue
    x=raw[np.linspace(0,len(raw)-1,min(512,len(raw)),dtype=int)]
    p=poses[i]
    split=train if i in d['train'] else valid
    split[i]=(x-p['translation'])@np.asarray(p['rotation'])/g['shared_scale']
assert sorted(train)==d['train'] and sorted(valid)==d['valid']
sample=lambda v,f:sample_mesh_surface(v,f,32768,stable_seed(0,uid))
assert sha(old/'book.ply')==d['candidate']
anchor=sample(*read_ascii_mesh_ply(old/'book.ply')[:2])
surfaces={'baseline':anchor}
meshes={'baseline':d['candidate']}
details={}
for tag,i,idx in [('early',0,5),('early',1,45),('late',0,65),('late',1,85)]:
    r=read(Path(tag)/f'{i:02}.json')
    assert r['track_uid']==uid and r['seq']==g['sequence_id'] and r['random_seed']==0
    assert r['actual_reference_frame']==f'{idx:05}' and idx in train
    assert r['checkpoint_id']==obj['checkpoint_id']
    assert r['input']['mask_sha256']==tr['observations'][idx]['raw_mask']['sha256']
    assert r['input']['rgb_sha256']==seq[idx]['sha256'] and r['input']['pointmap_sha256']==geo[idx]['local_raw']['sha256']
    file=Path(tag)/r['mesh']
    assert sha(file)==r['sha256']
    v,f,c=read_ascii_mesh_ply(file)
    hint=completion_cue_to_scene_placement(transform=CompletionTransform.from_dict(r['transform']),
                canonical_coordinate=CoordinateMetadata.from_dict(g['canonical_mesh']['coordinate']),
                reference_c2w=np.array(geo[idx]['t_world_from_camera']))
    rot=np.asarray(poses[idx]['rotation']).T@np.asarray(hint.rotation)
    aligned=align_principal_frames(v,sample(v,f),anchor,rot)
    factors=fit_visible_axes(sample(aligned,f),train)
    name=f'book{idx:02}'
    path=Path(name+'.ply')
    write_mesh_ply(path,(aligned*factors).astype('f4'),f,c)
    surfaces[name]=sample(*read_ascii_mesh_ply(path)[:2])
    meshes[name]=sha(path)
    details[name]=dict(source=str(file),sha=r['sha256'],factors=factors.tolist(),hint=rot.tolist())
    print(name,factors,flush=True)
gate=select_by_track(surfaces,valid,anchor='baseline')
assert gate.median_distances['baseline']==d['gate']['median_distances']['candidate']
best=min(details,key=lambda k:(gate.median_distances[k],k))
choice=dict(train=sorted(train),valid=sorted(valid),details=details,meshes=meshes,gate=asdict(gate),best_new=best,
            fit=sha(Path(__file__)),module=sha(Path('multiview.py')),old_fit=sha(old/'visible.py'))
with open('decision.json','x') as f:json.dump(choice,f,allow_nan=False,indent=2)
print(gate,flush=True)
