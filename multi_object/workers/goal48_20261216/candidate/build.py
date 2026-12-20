"""Only refine motion with the new penalty where an input-side mesh update was made."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'shape'))
from measure import *
D=Path(__file__).resolve().parent
from feed import Source
import cog4d.grounding
wheel=check(next((L.parent/'release').glob('*.whl')),'74d3d20b1f73197107b8013c249f868b933c74bf690c3984152f50210c1da262')
cog4d.grounding.__path__.append(str(wheel)+'/cog4d/grounding')
from cog4d.grounding.models import PoseState
from silhouette_center import smooth_pose_centers
check(D/'silhouette_center.py','8d44ec67298dd420ddc30997007aede670da9c9684addb2b459afb30cc22a931')
V=D.parent/'guided'
pred=read(V/'lock.json','3f9cb00dfbfacb2e2ebeb2afeefe0844a9ff10756c4a2ca0cd058a4973a27f72')
motion=read(D.parent/'motion/lock.json','018f468be557671d6fe8d812a901e3c0089475f0e35bab035225e168b97dd389')
simple=read(L.parent/'temporal/simple.json',lock['simple'])
assert motion['base']==sha(V/'lock.json')
def work(i):
    a=pred['rows'][i]
    rec=dict(i=i,s=a['s'],u=a['u'],src=a['src'],path=a['path'],choice='uniform',variants={})
    src=Source(i)
    assert src.details['src']==a['src']
    x=sample_mesh_surface(src.v,src.f,4096,stable_seed(0,a['u']))
    raw={j:PoseState(np.array(r['rotation']),np.array(r['translation']))for j,r in src.poses.items()}
    frozen=simple['rows'][i]['translations']
    ref=smooth_pose_centers(x,src.scale,raw)
    std=smooth_pose_centers(x,src.scale,raw,motion_weight=16.)
    rec['n']=len(raw)
    assert len(ref)==len(std)==len(frozen)
    p=motion['rows'][i]['variants']
    base_error=0.;new_error=0.
    for j,pose in raw.items():
        f=f'{j:05d}'
        t=np.array(frozen[f])
        base_error=max(base_error,float(np.linalg.norm(t-ref[j].translation)))
        correction=p['control'].get('poses',{}).get(f)
        offset=np.array(correction['translation'])-t if correction else np.zeros(3)
        new_error=max(new_error,float(np.linalg.norm(np.asarray(p['center']['poses'][f]['translation'])-std[j].translation-offset)))
        assert np.array_equal(std[j].rotation,pose.rotation)
    assert max(base_error,new_error)<1e-10
    rec.update(base_check=base_error,new_check=new_error)
    # Keep the same G46 underlying center samples. Do not retune orientation.
    if a['choice']=='uniform':return rec
    v=a['variants'][a['choice']]
    assert v['mesh']!=a['src']
    spec=dict(file=str(V/v['file']),mesh=v['mesh'])
    qs={f'{j:05d}':dict(rotation=q.rotation.tolist(),translation=q.translation.tolist())for j,q in std.items()}
    rec['variants']={'fixed_R':dict(**spec,poses=qs),'pivot':dict(**spec,poses=p['center']['poses'])}
    rec['choice']='fixed_R'
    print('updated',i,a['s'],len(qs))
    return rec
if __name__=='__main__':
    with ProcessPoolExecutor(10)as pool:rows=list(pool.map(work,range(16)))
    assert sum(t['n']for t in rows)==1944
    path=D/'lock.json'
    save(path,dict(**header(__file__),anchor=lock['anchor'],simple=lock['simple'],source=sha(V/'lock.json'),api=sha(D/'silhouette_center.py'),rows=rows))
    print(sha(path))
