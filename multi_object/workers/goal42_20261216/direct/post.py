"""Cam1 only, refine a shared radius then propagate a sustained contact constraint if supported."""
from pathlib import Path
import sys,time
from concurrent.futures import ProcessPoolExecutor
OUT=Path(__file__).resolve().parent
W=OUT.parents[1]/'goal37_20261216/swap'
R=W.parent/'package'
E=W.parents[1]/'goal36_20261216'
sys.path.insert(0,str(E/'fit'))
from shared import B,D,G,P,read,check,sha,save,header,plans,np
new=check(next(R.glob('*.whl')),'ade43f9321ead6b4c4154d2a7788bf3d2919638d61b7ada2ddc7592083c87df3')
sys.path.insert(0,str(new))
from cog4d.evaluation.geometry import stable_seed
import cog4d.grounding.rigid_scene as api
assert str(new) in api.__file__
wheel='2c0584e99babb7e05cfe985b15c96359fe66b859d36734f9c2b1d60f7574e569'
lock=read(G/'lock.json','7c37b9033c9081fbc83710bbf158b9b11750766ac02b3911c8d57e451c14ca32')
prior=read(P/'pairs.json','871d0f80c9e98c24bb8b4c82b42b3be5624c1b4cb16b5d5e8f061590a32e926d')
from cog4d.grounding.models import PoseState
from cog4d.grounding.sphere_refinement import SphereFrame
from cog4d.grounding.contact_refinement import fit_sphere
from cog4d.io.mesh import read_ascii_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface
Q=B/'goal08_20261215/geometry/samples'
contour=read(Q/'inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d')
source=E/'stages/steps.json'
steps=read(source,'ddc13d4e5e0e6084cdb008bce8150bd8bdc62b056af9255f0412d6fce091111d')
assert steps['wheel']==wheel and steps['script']==sha(source.parent/'predict.py')
RigidTrack=api.RigidTrack
from cog4d.grounding.scale_postfit import fit_scale_center,apply_scale_center
from dataclasses import asdict
align=read(W/'plan.json','d97995b07951978e3e1dd7345cff12d83a9a104e65c2c0c2542b8405b2b1c0ec')
base=read(W/'refit.json','0f49ceea03d60c9a84110f89269ea75b6f8346c73327f0bc2b0eec271aeec816')
assert base['plan']==sha(W/'plan.json')and base['script']==sha(W/'refit.py')and align['poses']==sha(source)
def active(i):
    return OUT if (OUT.parent/'match'/f'change{i}.json').is_file() else B/'goal41_20261216/direct'
def scene(s):
    tracks={};observations={};outputs={}
    with np.load(check(G/(s+'.npz'),lock['scenes'][s]['hash']))as z:X=z['X']
    for i,t in enumerate(steps['rows']):
        if s!=t['s']:continue
        u=t['u'];m=align['rows'][i];raw=base['rows'][i]
        assert (s,u,t['cache'],t['points'])==(raw['s'],raw['u'],raw['cache'],raw['points']) and m['mesh']==raw['mesh']
        q=raw['poses']['joint']['dense']
        scale,={a['scale']for a in q.values()}
        v,f,_=read_ascii_mesh_ply(check(W/m['file'],m['mesh']))
        seed=stable_seed(0,u)
        cloud=sample_mesh_surface(v,f,65536,seed)
        cloud32=sample_mesh_surface(v,f,32768,seed)*scale
        poses={int(k):PoseState(np.array(a['rotation']),np.array(a['translation']))for k,a in q.items()}
        a=prior['scenes'][s][u]
        fn=active(i).parent/'fit'/f'points_fresh{i}.npz'
        frames=[]
        with np.load(check(fn,t['points']))as z:
            for j,p in sorted(poses.items()):
                T=X[j].astype(float);A=T[:3,:3]
                xyz=z[str(j)][:,3:].astype(float)*t['factor']
                frames.append((j,xyz,A.T@p.rotation,(p.translation-T[:3,3])@A))
        fit=fit_scale_center(cloud32,frames)
        scale,states=apply_scale_center(scale,poses,fit)
        assert states.keys()==poses.keys()
        outputs[u]=dict(s=s,u=u,mesh=m['mesh'],n=len(poses),fit=asdict(fit),tangent=[],contact=[])
        tracks[u]=RigidTrack(cloud,scale,states)
        if fit_sphere(cloud*scale) is not None:
            spec=next(c for c in contour['rows']if (c['s'],c['u'])==(s,u))
            support={}
            with np.load(check(Q/spec['file'],spec['sha256']))as cam:
                for j,xyz,_,_ in frames:
                    if 'u'+str(j)not in cam:continue
                    uv=cam['u'+str(j)].astype(float).reshape(-1,2)
                    rays=np.column_stack(((uv+.5)/[1920,1080],np.ones(len(uv))))@cam['K']
                    support[j]=SphereFrame(xyz,X[j].astype(float),rays)
            observations[u]=support
    updated=api.refine_rigid_scene(tracks,observations,{i:t.astype(float)for i,t in enumerate(X)})
    for u,row in outputs.items():
        track=tracks[u]
        if u in updated:
            v=updated[u]
            row.update(tangent=list(v.tangent_frames),contact=list(v.contact_frames))
            track=RigidTrack(track.surface,v.shared_scale,v.poses)
        row['poses']={f'{j:05d}':dict(rotation=p.rotation.tolist(),translation=p.translation.tolist(),scale=track.shared_scale)for j,p in track.poses.items()}
        print(s,u,row['fit']['reason'],len(row['tangent']),len(row['contact']),flush=True)
    return list(outputs.values())
if __name__=='__main__':
    s=sys.argv[1]
    ids=[i for i,t in enumerate(steps['rows'])if t['s']==s]
    assert len(ids)>0
    files={}
    for i in ids:
        file=active(i)/f'pred_fresh{i}.json'
        assert (active(i)/f'fresh{i}.status').read_text().strip()=='0'
        m=read(file)
        check(active(i)/'refit.py',m['script'])
        a=read(active(i).parent/'fit'/f'fresh{i}.json',m['source'])
        check(active(i).parent/'fit'/'solve.py',a['script'])
        r=a['row'];t=steps['rows'][i];q=align['rows'][i]
        assert m['mesh']==r['mesh'] and m['u']==r['u']==t['u']==q['u']
        assert m['s']==r['s']==t['s']==q['s']==s and t['factor']==m['depth']
        assert m['slot']==i==r['slot'] and m['frames'] and m['arm']=='fresh'
        assert m['poses']['joint'].keys()==r['native']['poses']['joint'].keys()
        t.update(cache=r['cache'],points=m['points'])
        q.update(file=str(B/m['path']),mesh=m['mesh'])
        base['rows'][i]=dict(s=s,u=q['u'],cache=r['cache'],points=m['points'],mesh=m['mesh'],poses={'joint':{'dense':m['poses']['joint']}})
        files[i]=sha(file)
    if all(base['rows'][i]['poses']['joint']['dense']for i in ids):
        out=scene(s)
    else:
        out=[dict(s=s,u=align['rows'][i]['u'],mesh=align['rows'][i]['mesh'],poses=base['rows'][i]['poses']['joint']['dense'],reason='empty_track_fallback') for i in ids]
    for j in out:
        data=next(base['rows'][i]for i in ids if base['rows'][i]['u']==j['u'])
        assert j['poses'].keys()==data['poses']['joint']['dense'].keys()
        assert len({t['scale']for t in j['poses'].values()})<=1
    p=OUT/f'post_{s}.json'
    save(p,dict(**header(__file__),proof=sha(W/'combine.py'),files=files,package=sha(new),rows=out))
    print(s,len(out),sha(p),time.ctime(),flush=True)
