"""Full OA and SG on G43 plus one center pass. Predeclare uniform and independent-weight alternatives."""
from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
import sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
g43=here.parents[1]/'goal43_20261216/background'
assert hashlib.sha256((g43/'score.py').read_bytes()).hexdigest()=='1c7b2ffb51b1bc3794719d81ee1e59ff935de5ddd70b1cc19761283faed96383'
def module(path,name):
    spec=spec_from_file_location(name,path)
    m=module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m
frozen=module(g43/'score.py','background43')
from background43 import read,check,sha,g,fast,p,ctrl,surfaces,poses,scene,provenance,save,base,refpoints,transforms,original,co,B,np
assert __debug__ and int((here/'metric.status').read_text())==0
S=here.parent/'solve'
plan=read(here/'pred.json','0f38f2a1fd95c3e48a941a8c10c9c6a6d835a65a63d85cab5e394da5a38c0ed7')
data=read(here/'metrics.json',(here/'metric.log').read_text().split()[-1])
assert data['plan']==sha(here/'pred.json') and data['protocol']==p.to_dict() and data['refs']==co.pins
prev={(r['s'],r['u'],r['oid'],r['i'],r['ref']):r['scores']['G43_center']for r in data['rows']}
uniform=read(here/'simple.json',(here/'simple.log').read_text().split()[-1])
assert uniform['source']==data['plan'] and uniform['script']==sha(here/'simple.py')
lookup={}
for t,m in zip(plan['rows'],uniform['rows'],strict=True):
    assert (m['s'],m['u'])==(t['s'],t['u']) and m['n']==t['n']
    lookup[t['s'],t['u']]=dict(weighted=t['t43'],uniform=m['translations'])
def task(k):
    (s,u,o,f),b=k
    label=f'{s}_cam1_all:{o}:{f}'
    y=refpoints(k[0],b,label)
    old=ctrl[s,u,o,int(f),b]
    assert old['status']=='evaluated'
    out={'G43':dict(oa=old['oa'],sg=old['global_sg'])};failed=[]
    for key,positions in lookup[s,u].items():
        x=scene(surfaces[s,u],dict(poses[s,u][f],translation=positions[f]))
        def metric(t,tol):return fast.surface_metrics(g.apply_similarity(x,t),y,tol,p.nn_chunk_size).to_dict()
        sg=metric(transforms[s,b,'hybrid_global'],p.sg_threshold_m)
        if key=='weighted':assert sg==prev[s,u,o,int(f),b]
        try:fit=fast.estimate_proper_similarity(x,y,p,g.stable_seed(0,label+':oa'))
        except ValueError:
            failed.append(key);zero=base.SurfaceMetrics.zero().to_dict()
            out[key]=dict(oa=zero,sg=zero)
        else:out[key]=dict(oa=metric(fit.transform,p.oa_threshold_m),sg=sg)
    return dict(s=s,u=u,oid=o,i=int(f),ref=b,scores=out,failed=failed)
if __name__=='__main__':
    start=time.monotonic();out=[]
    with ProcessPoolExecutor(30)as pool:
        for i,r in enumerate(pool.map(task,sorted(original),chunksize=2),1):
            out.append(r)
            if i%800==0 or i in (1,3878):print(i,round(time.monotonic()-start,2))
    assert len(out)==3878
    file=here/'full.json'
    save(file,dict(**provenance(__file__),control=sha(g43.parent/'path/scores.json'),kernel=sha(Path(fast.__file__)),plan=sha(here/'pred.json'),simple=sha(here/'simple.json'),rows=out))
    print(sha(file))
