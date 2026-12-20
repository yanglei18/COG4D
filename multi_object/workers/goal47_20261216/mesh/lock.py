from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,time
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parents[1]/'goal36_20261216/fit'))
from shared import B,sha,check,read,save,header,Z,install,np
wheel=install(Z,'2c0584e99babb7e05cfe985b15c96359fe66b859d36734f9c2b1d60f7574e569')
from cog4d.completion.registration import align_completions
from cog4d.evaluation.geometry import stable_seed,sample_mesh_surface
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
D=B/'goal14_20261215/completion'
G=B/'goal46_20261216'
plan=read(D/'plan.json','ed80616e44c34a690ed42610f4470f60f9befdc7cbbc65b60f6fe56b533816f9')
anchor=read(G/'shape/lock.json','ca0c60c482e88b6682eced810718114b3187cc926379444eb20a0f70075b401d')
uniform=read(G/'temporal/simple.json','c2fbd99995437a4b2c257f1e62cda938d656fe3b6f108b892636d1e0e07edb7a')
assert __debug__ and anchor['post']==sha(B/'goal43_20261216/path/post.json')
jobs=[]
for t,a,m in zip(plan,anchor['rows'],uniform['rows'],strict=True):
    assert (t['scene'],t['uid'])==(a['s'],a['u'])==(m['s'],m['u'])
    for name in ['baseline','proposal']:
        for sd in (0,42):
            spec=next(v for v in t['jobs']if v['idx']==t[name] and v['seed']==sd)
            n=sum(len(x['jobs'])for x in plan[:t['index']] if x['slot']==t['slot'])+t['jobs'].index(spec)
            p=D/f"batch{t['slot']}"/f"{n:02}.json"
            z=read(p)
            assert z['plan_sha']==sha(D/'plan.json') and (z['scene'],z['track_uid'])==(a['s'],a['u'])
            assert z['idx']==t[name] and z['random_seed']==sd and z['actual_reference_frame']==spec['frame_id']
            assert z['input']==dict(frame_index=spec['idx'],**{k:v for k,v in spec.items()if k not in ('idx','seed')})
            assert z['backend']['checkpoint_sha256']==z['checkpoint_id']=='c2170f3ce4bb9219fe8c6ba36e1f6be87d8d077c7b530f693e32360cbf45ec4d'
            jobs.append((a,p,z,f'{name}_{sd}'))
def work(job):
    a,p,z,name=job
    i,s,u=a['i'],a['s'],a['u']
    v,f,c=read_ascii_mesh_ply(check(p.parent/z['mesh'],z['sha256']))
    w,h,_=read_ascii_mesh_ply(check(B/a['path'],a['src']))
    seed=stable_seed(0,u+':candidate')
    reg=align_completions(sample_mesh_surface(v,f,32768,seed),sample_mesh_surface(w,h,32768,seed))
    assert np.linalg.det(reg.pose.rotation)>.9999 and reg.scale>0
    x=reg.apply(v.astype(float))
    q=W/f'{name}_{i}.ply'
    assert not q.exists()
    write_mesh_ply(q,x,f,c)
    y,g,k=read_ascii_mesh_ply(q)
    assert np.allclose(x,y,atol=2e-6) and np.array_equal(f,g) and np.array_equal(c,k)
    print(time.ctime(),i,name,reg.error)
    return dict(s=s,u=u,i=i,name=name,idx=z['idx'],random_seed=z['random_seed'],record=str(p.relative_to(B)),record_sha=sha(p),
        source=z['sha256'],anchor=a['src'],seed=seed,scale=reg.scale,R=reg.pose.rotation.tolist(),t=reg.pose.translation.tolist(),
        error=reg.error,file=q.name,mesh=sha(q))
if __name__=='__main__':
    assert len(jobs)==64
    with ProcessPoolExecutor(24) as pool:rows=list(pool.map(work,jobs))
    save(W/'lock.json',dict(**header(__file__),anchor=sha(G/'shape/lock.json'),post=anchor['post'],simple=sha(G/'temporal/simple.json'),
        wheel=wheel,plan=sha(D/'plan.json'),rows=rows))
    print(sha(W/'lock.json'))
