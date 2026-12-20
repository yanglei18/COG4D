"""Score every changed pose under the frozen references; reuse unchanged G42 tuples."""
from pathlib import Path
import hashlib,sys,time
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
A=D.parents[1]/'goal38_20261216/check'
F=D
C=D.parent/'fit'
K=D.parents[1]/'goal39_20261216/testfast'
assert __debug__ and hashlib.sha256((A/'source.py').read_bytes()).hexdigest()=='e0bca69d1e2847215b9e105f9657f4c5c74795fb757ae314dfdb1e53428e4b34'
sys.path[:0]=[str(A),str(K)]
from source import *
from evaluate36 import SimilarityTransform
check(K/'fast.py','90a9fff44f61982263d5f9a7127e66c2c95522845c35175204555faba0b43c0c')
import fast
old=read(B/'goal23_20261215/paired/sg.json','8139593f18b862d2d0663eb72815f95cedc34a05253f0e943a6824f619dd97c8')
assert old['protocol']==p.to_dict()
static={(s,b):SimilarityTransform.from_dict(v[b]['raw']['transform'])for s,v in old['static'].items()for b in 'AB'}
assert len(static)==14

L=D.parent/'lift'
H=B/'goal41_20261216'
V=B/'goal42_20261216'
assert int((D/'post.status').read_text())==0
pred=read(D/'locked.json',(D/'run.log').read_text().split()[-1])
post=read(D/'post.json',(D/'post.log').read_text().split()[-1])
check(D/'run.py',pred['script']);check(D/'choice.py',pred['choice']);check(D/'compose.py',post['script'])
pins=read(L/'inputs.json','8c0c80dd6d9a05cd0deb7753d6ec0806dcb4bfe1bc9c6578c66b26547f860d8e')
pan=read(V/'scores/pan.json','fdc216be3da1d64851d939bcfe14e7f0a1f4533942058b2f16b19ea597a13ae1')
past=read(H/'distance/result.json','52b166efc2c13500eff42c063a49a5c822fcd9b29a65af6f2473d9cad88647e8')
ctrl={};poses={};baseline={};surf={}
arms={'framewise':'framewise','joint':'joint','path':'joint','combined':'combined'}
for i,t in enumerate(pins):
    src=V if i==10 else H
    d=read(src/'direct'/f'pred_fresh{i}.json',t['pred'])
    s,u=d['s'],d['u']
    cp=read((V if s=='pan'else H)/'direct'/f'post_{s}.json')
    assert cp['files'][str(i)]==t['pred']
    cp=next(q for q in cp['rows']if q['u']==u)
    newpost=read(D/f'post_{s}.json',post['files'][s])
    assert newpost['script']==post['script'] and newpost['source']==sha(D/'locked.json')
    r=next(q for q in newpost['rows']if q['u']==u)
    a=read(D/f'pred{i}.json',pred['files'][i])
    assert a['mesh']==d['mesh']==r['mesh']==cp['mesh'] and a['choice']==pred['choice']
    assert a['s']==s and a['u']==u and t['i']==i==a['i']
    x,f,_=co.read_ascii_mesh_ply(check(B/d['path'],d['mesh']))
    surf[s,u]=g.sample_mesh_surface(x,f,p.surface_sample_count,g.stable_seed(0,u+':mesh'))
    poses[s,u]=dict(**a['poses'],combined=r['poses'])
    baseline[s,u]=dict(**d['poses'],combined=cp['poses'])
    for k in arms:assert poses[s,u][k].keys()==baseline[s,u][arms[k]].keys()
    rows=read(H/'direct'/f'score{i}.json',past['inputs'][str(i)])['rows']if s!='pan' else [q for q in pan['rows']if q['u']==u]
    for q in rows:ctrl[s,u,q['oid'],q['i'],q['ref']]=q
assert len(ctrl)==len(original)==3878
def work(key):
    (s,u,o,f),b=key
    z=ctrl[s,u,o,int(f),b]
    out=dict(s=s,u=u,oid=o,i=int(f),ref=b,changed=[])
    label=f'{s}_cam1_all:{o}:{f}'
    y=None
    cached=[]
    for name,against in arms.items():
        q=poses[s,u][name].get(f)
        oldpose=baseline[s,u][against].get(f)
        if q==oldpose:
            out[name]=z[against]
            continue
        out['changed'].append(name)
        prior=next((v for t,v in cached if t==q),None)
        if prior is not None:
            out[name]=prior
            continue
        assert q is not None
        if y is None:y=refpoints(key[0],b,label)
        x=scene(surf[s,u],q)
        try:fit=fast.estimate_proper_similarity(x,y,p,g.stable_seed(0,label+':oa'))
        except ValueError:
            zero=base.SurfaceMetrics.zero().to_dict()
            out[name]=dict(status='alignment_failed',oa=zero,sg=zero,global_sg=zero)
        else:
            def metric(T,tol):return fast.surface_metrics(g.apply_similarity(x,T),y,tol,p.nn_chunk_size).to_dict()
            out[name]=dict(status='evaluated',oa=metric(fit.transform,p.oa_threshold_m),
                    sg=metric(transforms[s,b,'cached'],p.sg_threshold_m),global_sg=metric(transforms[s,b,'hybrid_global'],p.sg_threshold_m))
        cached.append((q,out[name]))
    return out
if __name__=='__main__':
    print('start',len(original),time.ctime(),flush=True)
    with ProcessPoolExecutor(28)as pool:rows=list(pool.map(work,sorted(original),chunksize=2))
    path=D/'scores.json'
    save(path,dict(**provenance(__file__),prediction=sha(D/'locked.json'),post=sha(D/'post.json'),
              kernel=sha(K/'fast.py'),source=sha(L/'inputs.json'),rows=rows))
    print('done',len(rows),time.ctime(),sha(path))
