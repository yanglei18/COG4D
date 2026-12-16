"""Refit both arms to the registered shapes using the original candidate initialization."""
from pathlib import Path
import sys,time
from concurrent.futures import ProcessPoolExecutor
W=Path(__file__).resolve().parent
E=W.parents[1]/'goal36_20261216'
sys.path.insert(0,str(E/'fit'))
from dense import (B,D,G,P,read,check,sha,save,header,lock,prior,plans,np,wheel,stable_seed,VisibleFrame,
                   sample_mesh_surface,read_ascii_mesh_ply,individual,neighbor)
plan=read(W/'plan.json','d97995b07951978e3e1dd7345cff12d83a9a104e65c2c0c2542b8405b2b1c0ec')
steps=read(E/'stages/steps.json',plan['poses'])
assert steps['dense']==sha(D/'dense.py')and steps['wheel']==wheel and plan['script']==sha(W/'align.py')
def solve(i):
    t=steps['rows'][i];r=plan['rows'][i]
    s,u=t['s'],t['u'];factor=t['factor']
    assert (s,u,i,t['mesh'])==(r['s'],r['u'],r['i'],r['anchor'])
    v,f,_=read_ascii_mesh_ply(check(W/r['file'],r['mesh']))
    mesh=sample_mesh_surface(v,f,8192,stable_seed(0,u))
    a=prior['scenes'][s][u]
    fn=P/a['file'] if t['points']==a['hash'] else D/f'updated{i}.npz'
    with np.load(check(G/(s+'.npz'),lock['scenes'][s]['hash']))as z:X=z['X']
    q=t['poses']
    frames={int(j):j for j in q['joint']['depth']}
    assert set(frames.values())==set(q['framewise']['depth'])
    dst={}
    with np.load(check(fn,t['points']))as z:
        for j in frames:
            seed=stable_seed(0,u+':'+str(j))
            dst[j]=VisibleFrame(z[str(j)].astype(float)[:,3:],X[j],(),seed)
    joint,n=neighbor(mesh,frames,q['joint']['depth'],dst,factor)
    frame,l=individual(mesh,frames,q['framewise']['depth'],dst,X,factor)
    assert joint.keys()==frame.keys()==q['joint']['dense'].keys()==q['framewise']['dense'].keys()
    assert len({x['scale'] for x in joint.values()})==1
    print(i,s,len(joint),n,l,time.asctime(),flush=True)
    return dict(s=s,u=u,mesh=r['mesh'],cache=t['cache'],points=t['points'],n=n,l=l,
                poses=dict(joint=dict(dense=joint),framewise=dict(dense=frame)))
if __name__=='__main__':
    print('start',time.asctime(),flush=True)
    with ProcessPoolExecutor(12)as pool:rows=list(pool.map(solve,range(16)))
    assert sum(len(r['poses']['joint']['dense'])for r in rows)==sum(len(t['poses']['joint']['depth'])for t in steps['rows'])
    save(W/'refit.json',dict(**header(__file__),plan=sha(W/'plan.json'),wheel=wheel,rows=rows))
    print(sha(W/'refit.json'),time.asctime(),flush=True)
