from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
import sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor
home=Path(__file__).resolve().parent
g43=home.parents[1]/'goal43_20261216/background'
assert hashlib.sha256((g43/'score.py').read_bytes()).hexdigest()=='1c7b2ffb51b1bc3794719d81ee1e59ff935de5ddd70b1cc19761283faed96383'
spec=spec_from_file_location('background43',g43/'score.py')
frozen=module_from_spec(spec)
sys.modules['background43']=frozen
spec.loader.exec_module(frozen)
from background43 import read,check,sha,g,fast,p,ctrl,surfaces,poses,scene,provenance,save,base,refpoints,transforms,original,co,B,np
assert __debug__ and int((home/'lock.status').read_text())==0
plan=read(home/'lock.json','db7569d0d3ce66e0d4624436699b4ccba452138e317fe7c4297492ce288e3e09')
check(home/'lock.py',plan['script'])
check(g43.parent/'path/post.json',plan['post'])
G=B/'goal46_20261216'
anchor=read(G/'shape/lock.json',plan['anchor'])
uniform=read(G/'temporal/simple.json',plan['simple'])
control=read(G/'temporal/full.json','95e0227540841fd6bc2eff556e14ce7258bccf528c07ca492545ed1fb4c5cf90')
assert control['simple']==plan['simple'] and control['protocol']==p.to_dict() and control['refs']==co.pins
prev={(r['s'],r['u'],r['oid'],r['i'],r['ref']):r['scores']['uniform']for r in control['rows']}
lookup={(r['s'],r['u']):r['translations'] for r in uniform['rows']}
meshes={}
for a in anchor['rows']:
    s,u=a['s'],a['u']
    x,h,_=co.read_ascii_mesh_ply(check(B/a['path'],a['src']))
    seed=g.stable_seed(0,u+':mesh')
    assert np.array_equal(surfaces[s,u],g.sample_mesh_surface(x,h,p.surface_sample_count,seed))
    arms={}
    for r in plan['rows']:
        if (r['s'],r['u'])!=(s,u):continue
        assert r['anchor']==a['src']
        v,f,_=co.read_ascii_mesh_ply(check(home/r['file'],r['mesh']))
        arms[r['name']]=g.sample_mesh_surface(v,f,p.surface_sample_count,seed)
    assert len(arms)==4
    meshes[s,u]=arms
assert len(meshes)==len(lookup)==16
def work(k):
    (s,u,o,f),b=k
    label=f'{s}_cam1_all:{o}:{f}'
    y=refpoints(k[0],b,label)
    out={'uniform':prev[s,u,o,int(f),b]};failed=[]
    q=dict(poses[s,u][f],translation=lookup[s,u][f])
    sg=transforms[s,b,'hybrid_global']
    def metric(x,t,tol):return fast.surface_metrics(g.apply_similarity(x,t),y,tol,p.nn_chunk_size).to_dict()
    assert metric(scene(surfaces[s,u],q),sg,p.sg_threshold_m)==out['uniform']['sg']
    for key,points in meshes[s,u].items():
        x=scene(points,q)
        try:fit=fast.estimate_proper_similarity(x,y,p,g.stable_seed(0,label+':oa'))
        except ValueError:
            failed.append(key);zero=base.SurfaceMetrics.zero().to_dict()
            out[key]=dict(oa=zero,sg=zero)
        else:out[key]=dict(oa=metric(x,fit.transform,p.oa_threshold_m),sg=metric(x,sg,p.sg_threshold_m))
    return dict(s=s,u=u,oid=o,i=int(f),ref=b,scores=out,failed=failed)
if __name__=='__main__':
    start=time.monotonic();out=[]
    with ProcessPoolExecutor(24)as pool:
        for i,r in enumerate(pool.map(work,sorted(original),chunksize=2),1):
            out.append(r)
            if i%300==0 or i in (1,3878):print(i,round(time.monotonic()-start,2))
    assert len(out)==3878
    path=home/'scores.json'
    save(path,dict(**provenance(__file__),control=sha(G/'temporal/full.json'),kernel=sha(Path(fast.__file__)),plan=sha(home/'lock.json'),rows=out))
    print(sha(path))
