"""OA sensitivity only. Lock barycentric points or Sim3 of the base for attribution."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, time, sys, importlib.util
import numpy as np

here=Path(__file__).resolve().parent
source=here/'score.py'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='0651bda7d7fe08b46d65eb6b065a95246e8bb1b8c9507a9e5ff0e9c3dda26d09'
spec=importlib.util.spec_from_file_location('scoring46',source)
m=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=m
spec.loader.exec_module(m)
assert int((here/'score.status').read_text())==0
locked=m.read(here/'scores.json',(here/'score.log').read_text().split()[-1])
index={(r['ref'],r['s'],r['u'],r['oid'],r['i']):r for r in locked['rows']}
assert len(index)==3878 and m.p.surface_sample_count==10000
aligned={}
arms={}
for t in m.plan['rows']:
    s,u=t['s'],t['u']
    arm=arms[s,u]=('tip' if t['choice']=='pivot' else t['choice'])
    v,f,_=m.co.read_ascii_mesh_ply(m.check(m.B/t['path'],t['src']))
    tri=np.asarray(v,dtype=np.float64)[f]
    areas=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    valid=areas>np.finfo(float).eps
    rng=np.random.default_rng(m.g.stable_seed(0,u+':mesh'))
    face=rng.choice(valid.sum(),size=10000,p=areas[valid]/float(np.sum(areas[valid])))
    uv=rng.random((10000,2))
    root=np.sqrt(uv[:,:1])
    weights=np.concatenate((1-root,root*(1-uv[:,1:]),root*uv[:,1:]),axis=1)
    idx=f[valid][face]
    def sample(x):return np.sum(np.asarray(x,dtype=np.float64)[idx]*weights[:,:,None],axis=1)
    assert np.array_equal(sample(v),m.surfaces[s,u])
    if arm!='uniform':
        z=t['variants'][arm]
        w,h,_=m.co.read_ascii_mesh_ply(m.check(here/z['file'],z['mesh']))
        assert np.array_equal(f,h)
        aligned[s,u]=sample(w)

def test(k):
    (s,u,o,f),b=k
    prior=index[b,s,u,o,int(f)]
    arm=arms[s,u]
    ref=prior['scores']['uniform']['oa']
    assert not prior['failed']
    vals=dict(base=ref,material_locked=ref,material_fit=ref,redrawn_locked=ref,standard=prior['scores'][arm]['oa'])
    fail=[]
    if arm!='uniform':
        label=f'{s}_cam1_all:{o}:{f}'
        y=m.refpoints(k[0],b,label)
        pose=dict(m.poses[s,u][f],translation=m.lookup[s,u]['uniform'][f])
        seed=m.g.stable_seed(0,label+':oa')
        def fit(x):return m.fast.estimate_proper_similarity(x,y,m.p,seed).transform
        def score(x,z):return m.fast.surface_metrics(m.g.apply_similarity(x,z),y,m.p.oa_threshold_m,m.p.nn_chunk_size).to_dict()
        x=m.scene(m.surfaces[s,u],pose)
        t=fit(x)
        assert score(x,t)==ref
        a=m.scene(aligned[s,u],pose)
        c=m.scene(m.meshes[s,u][arm],pose)
        vals['material_locked']=score(a,t)
        vals['redrawn_locked']=score(c,t)
        try:vals['material_fit']=score(a,fit(a))
        except ValueError:
            vals['material_fit']=m.base.SurfaceMetrics.zero().to_dict()
            fail.append('material_fit')
    return dict(s=s,u=u,oid=o,i=int(f),ref=b,scores=vals,failed=fail,arm=arm)

if __name__=='__main__':
    start=time.monotonic()
    out=[]
    with ProcessPoolExecutor(30) as pool:
        for i,r in enumerate(pool.map(test,sorted(m.original),chunksize=2),1):
            out.append(r)
            if i%400==0 or i in (1,3878):print(i,round(time.monotonic()-start,2),flush=True)
    assert len(out)==3878
    path=here/'material.json'
    m.save(path,dict(**m.provenance(__file__),control=locked['control'],kernel=locked['kernel'],plan=m.sha(here/'lock.json'),
         standard=m.sha(here/'scores.json'),diagnostic=True,rows=out))
    print(m.sha(path))
