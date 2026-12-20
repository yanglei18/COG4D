"""Reconsider existing G15 poses with current cam1 cloud and adjacent directions only."""
from pathlib import Path
import sys,hashlib,json,platform
import numpy as np
import scipy
from scipy.spatial import cKDTree
T=Path(__file__).resolve().parent
G15=T.parents[1]/'goal15_20261215'
pkg=T.parent/'package/final'
loader=G15/'center/inputs.py'
assert hashlib.sha256(loader.read_bytes()).hexdigest()=='bd7ffa76ef202998020cf42dfd687161354ff97ea605b4538653223121857c19'
new=next(pkg.glob('*.whl'))
assert hashlib.sha256(new.read_bytes()).hexdigest()=='02da0bb826d97f6b94a6372f1fd4089b74d51870cb3ddfd1f140fe0948acaf42'
sys.path[:0]=[str(new),str(loader.parent)]
from cog4d.grounding.dense_refinement import _view,_reconsider_rotations
assert str(new)in sys.modules[_view.__module__].__file__
from inputs import read,check,D,B,V,meshes,sha,tracks,ProcessPoolExecutor,read_ascii_mesh_ply,sample_mesh_surface,stable_seed,VisibleFrame,PoseState
pred=read(check(D/'pred.json','4f1feb69480f45ac93c228c3168ffad23acc1d3e2771f061806102ab70552807'))
states=read(check(G15/'temporal/lock.json','668cc18c83d1b4a624abc762ededcf156385b949413524b99bbd88d489fab0c7'))
axes=read(check(G15/'axes/lock.json',states['axes']))
digests={"ball":"5662ee19cdce3cdb8a39b520fae2b3052eb61d4d9153c4a841039ea0f07a8579","box_spin":"b68c1962950a39d19ce8628811172fd31000c9cbfb02f055158f4e8351882a38","multi_obj":"05a0174d769501fcbe373cefd96e2b19a5a63cbf8d9bc66238af6e366fd3186d","multi_obj_ball":"818f39b365570b1b5dd2f25aa491b497ee6e4448f852a3fed347e9993a66e922","pan":"4671d2570383c792c4ecac2a74b6163ab4cca0fb8b23f9be81da572d1cfda707","pyriamid_spin":"5b3503d1c2600ec48732403dec9bf5af8a7a2bd87a27b283f9346eca8f625932","spin":"c89157c674effc507e189d8ddb87bcb2a12b7e6fbdedf84a7dbe4ea04704095d"}
def work(job):
    r,a,l=job
    s,u=r['s'],r['u']
    assert (s,u)==(a['s'],a['u'])==(l['s'],l['u'])and r['mesh']==a['mesh']==l['mesh']
    base=r['poses']['irls']|a['delta']|l['joint']
    v,f,_=read_ascii_mesh_ply(check(meshes[s,u],r['mesh']))
    scale=tracks[s,u]['scale']
    assert {q['scale']for q in base.values()}=={scale}
    raw=sample_mesh_surface(v,f,8192,stable_seed(0,u))*scale
    mu=raw.mean(0);mesh=raw-mu;size=float(np.ptp(mesh,axis=0).max())
    h=read(check(V/(s+'.json'),digests[s]))['tracks'][u]['cache']
    factor=tracks[s,u]['depth_ratio']
    views={};frames={};first={};poses={}
    with np.load(check(V/s/(u+'.npz'),h))as z:
        for fid,q in sorted(base.items()):
            i=int(fid);k=str(i)
            if 'x'+k not in z:continue
            cam=z['T'+k].astype(float)
            p=PoseState(np.array(q['rotation']),np.array(q['translation']))
            data=VisibleFrame(z['x'+k].astype(float)*factor,cam,(),stable_seed(0,u+':'+str(i)))
            view=_view(data,p,mesh,size)
            if view is None:continue
            first[i]=(p.rotation,cam[:3,:3].T@(p.translation+p.rotation@mu-cam[:3,3]))
            frames[i]=data;views[i]=view
    if len(first)>=4:
        final=_reconsider_rotations(views,frames,first,mesh,cKDTree(mesh),size,1.)
        assert first.keys()==final.keys()
        for i,v in final.items():
            if v is first[i]:continue
            rot,center=v;cam=views[i].camera
            b=cam[:3,3]+cam[:3,:3]@center-rot@mu
            fid=f'{i:05d}';obj=PoseState(rot,b)
            poses[fid]=dict(base=base[fid],neighbor=dict(scale=scale,rotation=obj.rotation.tolist(),translation=obj.translation.tolist()))
    assert poses.keys()<=base.keys()
    print(s,u,len(base),len(views),len(poses),flush=True)
    return dict(s=s,u=u,n=len(base),views=len(views),mesh=r['mesh'],poses=poses,depth=factor,cache=h)
if __name__=='__main__':
    with ProcessPoolExecutor(12)as pool:rows=list(pool.map(work,zip(pred['rows'],axes['rows'],states['rows'],strict=True)))
    assert len(rows)==16 and sum(r['n']for r in rows)==1942
    with (T/'lock.json').open('x') as file:json.dump(dict(code=sha(Path(__file__)),seed=0,loader=sha(loader),wheel=sha(new),parent=sha(G15/'temporal/lock.json'),views=digests,env=[platform.python_version(),np.__version__,scipy.__version__],rows=rows),file,allow_nan=False)
    print('lock.json',sha(T/'lock.json'),flush=True)
