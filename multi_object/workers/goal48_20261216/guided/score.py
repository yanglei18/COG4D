from pathlib import Path
import sys,hashlib,time
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
L=D.parents[1]/'goal46_20261216/temporal'
assert __debug__ and hashlib.sha256((L/'full.py').read_bytes()).hexdigest()=='b0337f79b861bcda2dc77cde85e3d61bac86ab2208717e6ecac7eddca6a1e6c2'
sys.path.insert(0,str(L))
from full import read,check,sha,g,fast,p,surfaces,poses,scene,save,refpoints,original,lookup,co,transforms,base,provenance,B,np
ctrl=read(L/'full.json','95e0227540841fd6bc2eff556e14ce7258bccf528c07ca492545ed1fb4c5cf90')
prev={(r['s'],r['u'],r['oid'],r['i'],r['ref']):r['scores']['uniform']for r in ctrl['rows']}
assert len(prev)==len(original)==3878 and not any('uniform' in r['failed']for r in ctrl['rows'])
assert int((D/'build.status').read_text())==0
plan=read(D/'lock.json',(D/'build.log').read_text().split()[-1])
check(D/'build.py',plan['script'])
assert ctrl['simple']==plan['simple'] and ctrl['protocol']==p.to_dict() and ctrl['refs']==co.pins
meshes={};index={}
for a in plan['rows']:
    s,u=a['s'],a['u']
    x,h,c=co.read_ascii_mesh_ply(check(B/a['path'],a['src']))
    seed=g.stable_seed(0,u+':mesh')
    assert np.array_equal(surfaces[s,u],g.sample_mesh_surface(x,h,p.surface_sample_count,seed))
    arms={}
    for key,r in a['variants'].items():
        v,f,k=co.read_ascii_mesh_ply(check(D/r['file'],r['mesh']))
        assert np.array_equal(f,h) and np.array_equal(c,k)
        arms[key]=g.sample_mesh_surface(v,f,p.surface_sample_count,seed)
    meshes[s,u]=arms
    index[s,u]=a
assert len(meshes)==len(lookup)==16
def work(k):
    (s,u,o,f),b=k
    label=f'{s}_cam1_all:{o}:{f}'
    y=refpoints(k[0],b,label)
    out={'uniform':prev[s,u,o,int(f),b]};failed=[]
    q=dict(poses[s,u][f],translation=lookup[s,u]['uniform'][f])
    sg=transforms[s,b,'hybrid_global']
    def metric(x,t,tol):return fast.surface_metrics(g.apply_similarity(x,t),y,tol,p.nn_chunk_size).to_dict()
    assert metric(scene(surfaces[s,u],q),sg,p.sg_threshold_m)==out['uniform']['sg']
    for key,points in meshes[s,u].items():
        changes=index[s,u]['variants'][key].get('poses',{}).get(f,{})
        assert not changes or set(changes)=={'rotation','translation'}
        x=scene(points,dict(q,**changes))
        try:fit=fast.estimate_proper_similarity(x,y,p,g.stable_seed(0,label+':oa'))
        except ValueError:
            failed.append(key);zero=base.SurfaceMetrics.zero().to_dict()
            out[key]=dict(oa=zero,sg=zero)
        else:out[key]=dict(oa=metric(x,fit.transform,p.oa_threshold_m),sg=metric(x,sg,p.sg_threshold_m))
    return dict(s=s,u=u,oid=o,i=int(f),ref=b,scores=out,failed=failed)
if __name__=='__main__':
    start=time.monotonic();out=[]
    with ProcessPoolExecutor(32)as pool:
        for i,r in enumerate(pool.map(work,sorted(original),chunksize=2),1):
            out.append(r)
            if i%400==0 or i in (1,3878):print(i,round(time.monotonic()-start,2))
    assert len(out)==3878
    path=D/'scores.json'
    save(path,dict(**provenance(__file__),control=sha(L/'full.json'),kernel=sha(Path(fast.__file__)),plan=sha(D/'lock.json'),rows=out))
    print(sha(path))
