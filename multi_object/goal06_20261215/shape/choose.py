"""Select a single canonical mesh in prediction coordinates before the evaluator is run."""
from pathlib import Path
from dataclasses import asdict
import json,sys,platform,numpy as np,scipy
from concurrent.futures import ProcessPoolExecutor
from cog4d.io.artifacts import sha256_file as sha
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.completion import consensus,visible,multiview
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
from cog4d.correspondence.placement import completion_cue_to_scene_placement
from cog4d.contracts import CompletionTransform,CoordinateMetadata
D=Path(__file__).resolve().parent;B=D.parents[1]
sys.path.insert(0,str(B/'goal04_20261215/final'))
from refit import getmesh
Q=B/'goal04_20261215/final/separate';V=B/'goal02_20261215/visible'
read=lambda p:json.loads(p.read_bytes())
def checked(path,h):
    assert sha(path)==h, path
    return path
setup=read(D/'setup.json')
idx=read(checked(Q/'index.json',read(Q.parent/'split_result.json')['index']))
runs=read(checked(B/'round3/seven.json',setup['archive']))['scenes']
for p,h in setup['code'].items():checked(D/p,h)
def run(tag):
    assert (D/(tag+'.status')).read_text().strip()=='0'
    plan=setup['calls'][tag]
    s,lab=tag.split('__');u=plan['track']
    entry=idx['scenes'][s]
    t=read(checked(Q/entry['file'],entry['sha256']))['tracks'][u]
    r=B/'round3/runs'/runs[s]['run']/'run'
    tid,*ii=read(D/'tasks.json')[tag]
    tr=read(checked(r/'track_manifest.json',plan['manifest']))['tracks'][tid]
    assert t['label']==lab and tr['track_uid']==u
    g=next(x for x in read(r/'grounding_manifest.json')['tracks']if x['track_uid']==u)['grounded_track']
    coord=CoordinateMetadata.from_dict(read(checked(r/g['path'],g['sha256']))['canonical_mesh']['coordinate'])
    geo=read(checked(r/'geometry_manifest.json',runs[s]['geometry_manifest']))['frames']
    seq=read(r/'inputs/sequence_manifest.json')['frames']
    cache=read(V/(s+'.json'))['tracks'][u]['cache']
    train={};valid={}
    with np.load(checked(V/s/(u+'.npz'),cache)) as z:
        for i,q in t['poses'].items():
            if 'x'+i not in z:continue
            T=z['T'+i]
            assert np.allclose(T,geo[int(i)]['t_world_from_camera'])
            x=z['x'+i][:512]
            P=x@T[:3,:3].T+T[:3,3]
            (valid if int(i)//10%2 else train)[int(i)]=(P-q['translation'])@q['rotation']/t['scale']
    assert set(ii).issubset(train) and set(ii).isdisjoint(valid)
    def sample(v,f):return sample_mesh_surface(v,f,32768,stable_seed(0,u))
    anchor=sample(*read_ascii_mesh_ply(getmesh(s,t))[:2])
    surfaces={'base':anchor};details={}
    for j,i in enumerate(ii):
        proposal=D/tag/f'{j:02d}.json'
        x=read(proposal)
        assert x['random_seed']==0 and x['idx']==i and x['track_uid']==u and int(x['actual_reference_frame'])==i
        assert x['input']['rgb_sha256']==seq[i]['sha256'] and x['input']['pointmap_sha256']==geo[i]['local_raw']['sha256']
        assert x['input']['mask_sha256']==tr['observations'][i]['raw_mask']['sha256']
        hint=completion_cue_to_scene_placement(transform=CompletionTransform.from_dict(x['transform']),canonical_coordinate=coord,reference_c2w=np.array(geo[i]['t_world_from_camera']))
        rot=np.array(t['poses'][str(i)]['rotation']).T@np.array(hint.rotation)
        U,_,Vt=np.linalg.svd(rot);assert np.linalg.norm(U@Vt-rot)<1e-4
        name='frame_'+str(i)
        v,f,c=read_ascii_mesh_ply(checked(D/tag/x['mesh'],x['sha256']))
        meta=dict(manifest=sha(proposal),source=x['sha256'],frame=i)
        details[name]=meta
        try:aligned=multiview.align_principal_frames(v,sample(v,f),anchor,U@Vt)
        except ValueError as exc:
            meta['rejected']=str(exc)
            continue
        factors=visible.fit_visible_axes(sample(aligned,f),train)
        vv=(aligned*factors).astype('f4')
        path=D/tag/(name+'.ply')
        write_mesh_ply(path,vv,f,c)
        surfaces[name]=sample(*read_ascii_mesh_ply(path)[:2])
        meta.update(mesh=sha(path),factors=factors.tolist())
    choice=consensus.select_by_track(surfaces,valid,anchor='base')
    info=dict(scene=s,uid=u,seed=0,input=entry['sha256'],anchor=t['mesh_sha256'],cache=cache,train=sorted(train),validation=sorted(valid),details=details,gate=asdict(choice))
    print(tag,choice,flush=True)
    return tag,info
if __name__=='__main__':
    target=D/'choice.json'
    assert not target.exists()
    with ProcessPoolExecutor(7) as pool:tracks=dict(pool.map(run,setup['calls']))
    with target.open('x') as f:json.dump(dict(code={m.__name__:sha(Path(m.__file__)) for m in [multiview,visible,consensus]},script=sha(Path(__file__)),source=sha(D/'setup.json'),tracks=tracks,env=[platform.python_version(),np.__version__,scipy.__version__]),f,indent=1,allow_nan=False)
