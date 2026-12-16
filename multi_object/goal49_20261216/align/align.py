"""Diagnostic only. G48 fixed_R/A, unchanged SG. No metric-driven selection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
D=here.parents[1]/'goal48_20261216/candidate'
assert __debug__ and hashlib.sha256((D/'score.py').read_bytes()).hexdigest()=='0651bda7d7fe08b46d65eb6b065a95246e8bb1b8c9507a9e5ff0e9c3dda26d09'
from importlib.util import module_from_spec,spec_from_file_location
spec=spec_from_file_location('candidate48',D/'score.py')
candidate=module_from_spec(spec)
sys.modules['candidate48']=candidate
spec.loader.exec_module(candidate)
from candidate48 import read,sha,g,fast,p,surfaces,poses,scene,save,refpoints,original,lookup,co,index,meshes,transforms
G=read(D/'scores.json','72f4aac727cc7beeacf182df112d3127b2bb1f841cf41319f68c2339daef7f0b')
assert G['script']==sha(D/'score.py') and G['plan']==sha(D/'lock.json')
assert G['refs']==co.pins and G['protocol']==p.to_dict() and G['kernel']==sha(Path(fast.__file__))
expect={(r['s'],r['u'],r['oid'],r['i']):r['scores'] for r in G['rows'] if r['ref']=='A'}
keys=sorted(k for k,b in original if b=='A')
assert len(keys)==len(expect)==1939 and p.random_seed==0

def basis(x):
    a=fast._pca_bases(x)
    if np.linalg.det(a)<0: a[:,2]*=-1
    return a

def extent(x,b):
    return np.diff(np.percentile(x@b,[1,99],axis=0),axis=0)[0]

def task(k):
    s,u,o,i=k
    label=f'{s}_cam1_all:{o}:{i}'
    y=refpoints(k,'A',label)
    q=dict(poses[s,u][i],translation=lookup[s,u]['uniform'][i])
    arm=index[s,u]['choice']
    points=surfaces[s,u]
    if arm=='fixed_R':
        points=meshes[s,u][arm]
        q.update(index[s,u]['variants'][arm]['poses'][i])
    else: assert arm=='uniform'
    x=scene(points,q)
    sg=fast.surface_metrics(g.apply_similarity(x,transforms[s,'A','hybrid_global']),y,p.sg_threshold_m,p.nn_chunk_size).to_dict()
    assert sg==expect[s,u,o,int(i)][arm]['sg']
    assert len(x)==len(y)==10000
    fit=fast.estimate_proper_similarity(x,y,p,g.stable_seed(0,label+':oa'))
    t=fit.transform
    default=t.scale,np.array(t.rotation),np.array(t.translation)
    tx,ty=cKDTree(x),cKDTree(y)
    bx,by=basis(x),basis(y)
    def neighbors(z,n):
        a,r,b=z
        d,j=ty.query(a*(x[:n]@r.T)+b)
        e,h=tx.query((y[:n]-b)@r/a)
        return d,j,a*e,h
    def objective(z,n=10000):
        d,_,e,_=neighbors(z,n)
        return (d.mean()+e.mean())/2
    def refine(z,n,steps,sigma=None):
        # IRLS for symmetric absolute distances. Weight floor follows sampling density.
        for _ in range(steps):
            d,j,e,h=neighbors(z,n)
            if sigma is None:
                w=1/np.maximum(np.r_[d,e],floor)
            else:
                w=1/(sigma**2*z[0]/scale+np.r_[d,e]**2)
            w/=w.sum()
            f=np.vstack([x[:n],x[h]])
            l=np.vstack([y[j],y[:n]])
            m=w@f
            v=w@l
            f-=m
            U,S,V=np.linalg.svd(((l-v).T*w)@f)
            if np.linalg.det(U@V)<0:
                U[:,-1]*=-1
                S[-1]*=-1
            r=U@V
            a=S.sum()/np.einsum('i,ij,ij',w,f,f)
            if sigma is not None:
                a=np.sqrt(np.einsum('i,ij,ij',w,l-v,l-v)/np.einsum('i,ij,ij',w,f,f))
            assert a>0
            z=a,r,v-a*r@m
        return z
    def report(z):
        a,r,b=z
        assert abs(np.linalg.det(r)-1)<1e-8
        xx=a*(x@r.T)+b
        d,_,e,_=neighbors(z,10000)
        return dict(scale=a,combined_scale=q['scale']*a,R=r.tolist(),t=b.tolist(),
                    mm=[v.mean()*1000 for v in (d,e)],p90=[np.percentile(v,90)*1000 for v in (d,e)],
                    ratio=(extent(xx,by)/extent(y,by)).tolist(),
                    **fast.surface_metrics(xx,y,p.oa_threshold_m,p.nn_chunk_size).to_dict())
    base=report(default)
    assert all(base[k]==v for k,v in expect[s,u,o,int(i)][arm]['oa'].items())
    mx,my=x.mean(0),y.mean(0)
    scale=np.linalg.norm(y-my)/np.linalg.norm(x-mx)
    floor=np.linalg.norm(y-my)/len(y)*2
    candidates=[]
    for perm in Rotation.create_group('O').as_matrix():
        for twist in Rotation.from_rotvec(np.vstack([np.zeros(3),np.eye(3)*np.pi/4])).as_matrix():
            r=by@twist@perm@bx.T
            z=scale,r,my-scale*r@mx
            candidates.append(z)
    starts=[default]+sorted(candidates,key=lambda z:objective(z,384))[:3]
    coarse=[refine(z,1536,24) for z in starts]
    best=min([default]+coarse,key=objective)
    final=min([best,refine(best,10000,24)],key=objective)

    # Symmetric Cauchy loss. Use RMS size to define bandwidth, independent of metric threshold.
    sigma=.08*np.linalg.norm(y-my)/np.sqrt(len(y))
    def loss(z):
        d,_,e,_=neighbors(z,10000)
        return np.log1p(np.r_[d,e]**2*scale/(z[0]*sigma**2)).mean()
    start=min([default,final]+coarse,key=loss)
    robust=min([start,refine(start,10000,18,sigma)],key=loss)
    diag=report(final)
    strong=report(robust)
    for info,z in zip([base,diag,strong],[default,final,robust]):
        info['loss']=loss(z)
    return dict(s=s,u=u,oid=o,i=int(i),arm=arm,sg=sg,base=base,diag=diag,strong=strong,sigma=sigma)

if __name__=='__main__':
    start=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(18) as pool:
        for i,r in enumerate(pool.map(task,keys),1):
            rows.append(r)
            if i%90==0 or i in (1,1939):print(i,round(time.monotonic()-start,2))
    file=here/'align.json'
    save(file,dict(script=sha(Path(__file__)),baseline=sha(D/'scores.json'),protocol=p.to_dict(),ref='A',
                   formal=False,environment=G['environment'],rows=rows))
    print(sha(file))
