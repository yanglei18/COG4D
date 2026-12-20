"""Recompute matched SG for both histories with/without final center smoothing."""
from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
import sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
g43=here.parents[1]/'goal43_20261216/background'
assert hashlib.sha256((g43/'score.py').read_bytes()).hexdigest()=='1c7b2ffb51b1bc3794719d81ee1e59ff935de5ddd70b1cc19761283faed96383'
spec=spec_from_file_location('background43',g43/'score.py')
frozen=module_from_spec(spec)
sys.modules['background43']=frozen
spec.loader.exec_module(frozen)
from background43 import read,check,sha,g,fast,p,ctrl,surfaces,poses,scene,provenance,save,base,refpoints,transforms,original,co,B,np
assert __debug__ and int((here/'run.status').read_text())==0
plan=read(here/'pred.json',(here/'run.log').read_text().split()[-1])
S=here.parent/'solve'
check(here/'predict.py',plan['script'])
check(S/'run.py',plan['operator'])
pred=read(S/'pred.json',plan['upstream'])
past=read(S/'scores.json','2faf55dc6b13696cc58750b8771cc25ab89d9a3b38f6810cf698520f4c8c1619')
assert past['protocol']==p.to_dict()and past['refs']==co.pins
prior={(r['s'],r['u'],r['oid'],r['i'],r['ref']):r['scores']['visible']['sg']for r in past['rows']}
lookup={}
for i,t in enumerate(plan['rows']):
    q=read(S/f'fit{i}.json',pred['files'][i])
    assert (i,t['s'],t['u'])==(q['i'],q['s'],q['u'])
    lookup[t['s'],t['u']]=(q['poses']['visible'],t)
def task(k):
    (s,u,o,f),b=k
    label=f'{s}_cam1_all:{o}:{f}'
    y=refpoints(k[0],b,label)
    def sg(q):
        x=scene(surfaces[s,u],q)
        return fast.surface_metrics(g.apply_similarity(x,transforms[s,b,'hybrid_global']),y,p.sg_threshold_m,p.nn_chunk_size).to_dict()
    sol,t=lookup[s,u]
    main=poses[s,u][f]
    v=sol[f]
    raw=sg(main);full=sg(v)
    assert raw==ctrl[s,u,o,int(f),b]['global_sg'] and full==prior[s,u,o,int(f),b]
    return dict(s=s,u=u,oid=o,i=int(f),ref=b,scores=dict(G46_no_center=sg(dict(v,translation=t['t0'][f])),G46=full,G43=raw,G43_center=sg(dict(main,translation=t['t43'][f]))))
if __name__=='__main__':
    start=time.monotonic();out=[]
    with ProcessPoolExecutor(18)as pool:
        for i,r in enumerate(pool.map(task,sorted(original),chunksize=3),1):
            out.append(r)
            if i%1000==0 or i in (1,3878):print(i,round(time.monotonic()-start,2),flush=True)
    assert len(out)==3878
    file=here/'metrics.json'
    save(file,dict(**provenance(__file__),control=sha(g43.parent/'path/scores.json'),kernel=sha(Path(fast.__file__)),plan=sha(here/'pred.json'),rows=out))
    print(sha(file))
