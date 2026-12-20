"""Pairwise controls. No reference files."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import sys,time
D=Path(__file__).resolve().parent
L=D.parent/'lift'
sys.path.insert(0,str(L))
from prepare import (B,G,H,Z,check,header,inputs,lock,new,np,install,last,
                     read,save,sha,solved)
wheel=install(Z,'2c0584e99babb7e05cfe985b15c96359fe66b859d36734f9c2b1d60f7574e569')
check(H/'paired.py',solved['script'])
sys.path.insert(0,str(H))
import paired
import choice
from choice import PoseState,VisibleFrame
from cog4d.evaluation.geometry import stable_seed,sample_mesh_surface
from cog4d.io.mesh import read_ascii_mesh_ply
proof=read(L/'lock.json','941cc11874c03197e85b37b40306969418147ce86ece4beeaa9c3fa7da28d0ab')
check(L/'inputs.json',proof['inputs'])
check(L/'prepare.py',proof['script'])
def run(i):
    r,d,root,rep=inputs(i)
    s,u=r['s'],r['u']
    hs=paired.load(root,rep)
    frames={int(j):f for j,f in d['frames'].items()}
    views=defaultdict(list)
    for h in hs:views[h.frame_index].append(h)
    assert set(frames)==set(views)
    with np.load(check(G/(s+'.npz'),lock['scenes'][s]['hash']))as z:T,X=z['T'],z['X']
    src=(new if i==10 else last)/'fit'/f'points_fresh{i}.npz'
    with np.load(check(src,d['points']))as z:
        cam={j:VisibleFrame(z[str(j)][:,3:].astype(float),X[j],tuple(views[j]),stable_seed(0,u+':'+str(j)))for j in frames}
    v,f,c=read_ascii_mesh_ply(check(B/d['path'],d['mesh']))
    mesh=sample_mesh_surface(v,f,8192,stable_seed(0,u))
    result={};audit={}
    for arm in ['joint','framewise']:
        q=d['poses'][arm]
        active={j:PoseState(np.array(q[f]['rotation']),np.array(q[f]['translation']))for j,f in frames.items() if f in q}
        scales={j:q[frames[j]]['scale'] for j in active}
        native={j:r['native']['poses'][arm][frames[j]]['scale']for j in active}
        def propose(seq):
            sc,={scales[j]for j in seq}
            return choice.proposals(mesh,sc,{j:active[j]for j in seq},{j:cam[j]for j in seq},
                {j:T[j]for j in seq},{j:native[j]for j in seq},d['depth'])
        ids=sorted(active)
        options=propose(ids) if arm=='joint' else {j:propose([j])[j] for j in ids}
        opts=[options[j]for j in ids]
        unary=[np.array([a.cost for a in g])for g in opts]
        picks={arm:[int(np.argmin(v))for v in unary]}
        if arm=='joint':
            sc,=set(scales.values())
            costs=choice.path_costs(opts,mesh.mean(0)*sc,float(np.ptp(mesh,axis=0).max()*sc),
                np.array([views[j][0].timestamp_seconds for j in ids]))
            picks['path']=choice.shortest(unary,costs)
        for name,opt in picks.items():
            output={};record={}
            for j,k in zip(ids,opt,strict=True):
                fr=frames[j]; z=options[j][k]
                if k==0:output[fr]=q[fr]
                else:output[fr]=dict(scale=scales[j],rotation=z.pose.rotation.tolist(),translation=z.pose.translation.tolist())
                record[fr]=dict(source=z.source,kept=len(options[j]),cost=z.cost,base=options[j][0].cost)
            assert output.keys()==q.keys()
            result[name]=output;audit[name]=record
    file=D/f'pred{i}.json'
    save(file,dict(**header(__file__),choice=sha(D/'choice.py'),lock=sha(L/'lock.json'),wheel=wheel,
        i=i,s=s,u=u,mesh=r['mesh'],cache=r['cache'],points=d['points'],poses=result,audit=audit))
    print(i,s,[sum(v['source']!='base'for v in a.values())for a in audit.values()],time.ctime(),flush=True)
    return sha(file)
if __name__=='__main__':
    with ProcessPoolExecutor(16) as pool:files=list(pool.map(run,range(16)))
    file=D/'locked.json'
    save(file,dict(**header(__file__),choice=sha(D/'choice.py'),wheel=wheel,files=files))
    print('done',sha(file))
