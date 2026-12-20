"""Evaluate new completions only on input points with the R6 train/valid split."""
from dataclasses import asdict
import json,platform
from pathlib import Path
import numpy as np,scipy
from cog4d.io.artifacts import sha256_file as sha
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
from cog4d.completion import multiview,consensus,visible
from cog4d.correspondence.placement import completion_cue_to_scene_placement
from cog4d.contracts import CompletionTransform,CoordinateMetadata
r=Path('../../round5/shape/bottle/run')
r6=Path('../../round6/shape')
read=lambda f:json.loads(f.read_text())
d=read(r6/'decision.json')['bottle']
assert sha(r/'full_run_manifest.json')==d['sha'] and sha(r6/'bottle.ply')==d['candidate']
uid=d['uid']
def checked(a):
    path=r/a['path']
    assert sha(path)==a['sha256']
    return path
track=read(r/'track_manifest.json')['tracks'][0]
assert track['track_uid']==uid
geo=read(r/'geometry_manifest.json')['frames']
seq=read(r/'inputs/sequence_manifest.json')['frames']
item=next(t for t in read(r/'grounding_manifest.json')['tracks'] if t['track_uid']==uid)
g=read(checked(item['grounded_track']))
completion=next(a for a in read(r/'completion_manifest.json')['objects'] if a['track_uid']==uid)
poses={o['frame_index']:o['pose'] for o in g['trajectory']['observations']}
train,valid={},{}
for o in track['observations']:
    i=o['frame_index']
    assert not o['owned_world_partial']['point_count']
    mask=np.load(checked(o['matching_support']),allow_pickle=False)
    x=np.load(checked(geo[i]['world_raw']),mmap_mode='r',allow_pickle=False)[mask]
    if len(x)<32:continue
    a=poses[i]
    x=x[np.linspace(0,len(x)-1,min(512,len(x)),dtype=int)]
    (train if i in d['train'] else valid)[i]=(x-a['translation'])@np.asarray(a['rotation'])/g['shared_scale']
assert sorted(train)==d['train'] and sorted(valid)==d['valid']
def sample(v,f):return sample_mesh_surface(v,f,32768,stable_seed(0,uid))
anchor=sample(*read_ascii_mesh_ply(r6/'bottle.ply')[:2])
surfaces={'base':anchor}
details={}
for j,i in enumerate((25,65,105,145)):
    row=read(Path(f'proposals/{j:02}.json'))
    assert row['idx']==i and i in train and row['random_seed']==0 and row['track_uid']==uid
    assert row['checkpoint_id']==completion['checkpoint_id'] and row['actual_reference_frame']==f'{i:05d}'
    assert row['input']['rgb_sha256']==seq[i]['sha256'] and row['input']['mask_sha256']==track['observations'][i]['raw_mask']['sha256'] and row['input']['pointmap_sha256']==geo[i]['local_raw']['sha256']
    path=Path('proposals')/row['mesh']
    assert sha(path)==row['sha256']
    v,f,c=read_ascii_mesh_ply(path)
    hint=completion_cue_to_scene_placement(transform=CompletionTransform.from_dict(row['transform']),canonical_coordinate=CoordinateMetadata.from_dict(g['canonical_mesh']['coordinate']),reference_c2w=np.array(geo[i]['t_world_from_camera']))
    rot=np.asarray(poses[i]['rotation']).T@np.asarray(hint.rotation)
    u,_,vt=np.linalg.svd(rot); assert np.linalg.norm(rot-u@vt)<1e-4
    name='ref'+str(i)
    try:aligned=multiview.align_axial_frames(v,sample(v,f),anchor,u@vt)
    except ValueError as e:
        details[name]=dict(rejected=str(e),source=sha(path));print(name,e);continue
    factors=visible.fit_visible_axes(sample(aligned,f),train)
    # Symmetric cross-section. Keep a common factor on the two transverse axes.
    axis=int(np.argmax(np.var(anchor,axis=0)))
    narrow=np.arange(3)!=axis
    factors[narrow]=factors[narrow].mean()
    out=Path(name+'.ply')
    assert not out.exists()
    write_mesh_ply(out,(aligned*factors).astype('f4'),f,c)
    surfaces[name]=sample(*read_ascii_mesh_ply(out)[:2])
    details[name]=dict(source=sha(path),mesh=sha(out),factors=factors.tolist(),hint=rot.tolist())
    print(name,factors,flush=True)
gate=consensus.select_by_track(surfaces,valid,anchor='base')
assert gate.median_distances['base']==d['gate']['median_distances']['candidate']
print(gate)
result=dict(uid=uid,gate=asdict(gate),train=sorted(train),valid=sorted(valid),details=details,base=d['candidate'],seed=0,selection=sha(Path(__file__)),kernel=sha(Path(multiview.__file__)),env=[platform.python_version(),np.__version__,scipy.__version__])
with open('decision.json','x') as file:json.dump(result,file,indent=2,allow_nan=False)
