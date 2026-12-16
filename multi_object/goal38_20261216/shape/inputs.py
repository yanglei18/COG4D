"""Frozen geometry, masks, camera trajectories and track poses. No evaluator-side imports."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, time
W = Path(__file__).resolve().parent
B = W.parents[1]
Q = B/'goal37_20261216/swap'
E = B/'goal36_20261216/fit'
sys.path.insert(0,str(E))
from shared import check,read,sha,save,header,np,G,plans
package=check(next((Q.parent/'package').glob('*.whl')),'ade43f9321ead6b4c4154d2a7788bf3d2919638d61b7ada2ddc7592083c87df3')
sys.path.insert(0,str(package))
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
from cog4d.grounding.contact_refinement import fit_sphere,fit_vessel
from cog4d.grounding.footprint import _orient
pred=read(Q/'combined.json','87f50f5e55dd31e7990defd61c3d79886f7cb5e8066af4ab2a7b7684a3f01d2f')
plan=read(Q/'plan.json','d97995b07951978e3e1dd7345cff12d83a9a104e65c2c0c2542b8405b2b1c0ec')
lock=read(G/'lock.json','7c37b9033c9081fbc83710bbf158b9b11750766ac02b3911c8d57e451c14ca32')
H=B/'goal08_20261215/geometry/samples'
src=read(H/'inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d')
tracks={(t['s'],t['u']):t for t in pred['rows']}
def contour(t):
    s,u=t['s'],t['u']
    a=next(q for q in src['rows'] if (q['s'],q['u'])==(s,u))
    with np.load(check(H/a['file'],a['sha256'])) as v:
        return dict(v)
def mesh(t):
    s,u=t['s'],t['u']
    assert t['mesh']==tracks[s,u]['mesh']
    a,b,c=read_ascii_mesh_ply(check(Q/t['file'],t['mesh']))
    pts=sample_mesh_surface(a,b,65536,stable_seed(0,u))
    return a,b,c,pts
def obs(t):
    s,u=t['s'],t['u']
    with np.load(check(G/(s+'.npz'),lock['scenes'][s]['hash']))as z:X=z['X'].astype(float)
    normal=next(np.asarray(r['n']) for r in src['planes'] if r['s']==s)
    q=tracks[s,u]
    scale,={r['scale'] for r in q['poses'].values()}
    ids,Rs,ts=[],[],[]
    for j,pose in sorted(q['poses'].items()):
        T=X[int(j)]
        ids.append(int(j))
        Rs.append(T[:3,:3].T@np.array(pose['rotation']))
        ts.append(T[:3,:3].T@(np.array(pose['translation'])-T[:3,3]))
    return np.array(ids),np.array(Rs),np.array(ts)/scale,normal
def extract(t):
    i=t['i']
    a,b,c,p=mesh(t)
    ids,R,T,n=obs(t)
    U,ctr,d=_orient(p)
    q=(p-ctr)@U
    bulk=np.median(abs((abs(q)*2/d).max(1)-1))
    corr=(R@U).transpose(0,2,1)@n
    signed=np.median(corr,axis=0)
    cam=contour(t)
    f=W/f'sample{i}.npz'
    with f.open('xb')as file:
        np.savez_compressed(file,x=p[:16384].astype('f4'),axis=U,center=ctr,size=d,i=ids,R=R,t=T,n=n)
    print(i,t['s'],len(ids),np.round(d,3),round(bulk,3),np.round(signed,3),np.round(np.median(np.abs(corr),axis=0),3),'spherical' if fit_sphere(p) else 'vessel' if fit_vessel(p) else '',flush=True)
    return dict(i=i,s=t['s'],u=t['u'],mesh=t['mesh'],file=f.name,digest=sha(f))
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:records=list(pool.map(extract,plan['rows']))
    save(W/'inputs.json',dict(**header(__file__),meshplan=sha(Q/'plan.json'),poses=sha(Q/'combined.json'),cameras=sha(G/'lock.json'),mask=sha(H/'inputs.json'),package=sha(package),rows=records))
    print(sha(W/'inputs.json'))
