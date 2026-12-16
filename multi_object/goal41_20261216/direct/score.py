"""Score independently predicted candidates using two fixed dev banks."""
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
pin=read(B/'goal39_20261216/reference/edges_post.json','c31c82f36cc8114efe766019c890ad150d2dbc9d74de0a780cba2a7ec9b33a00')
anchor={(v['s'],v['u']):v for v in pin['rows']}
assert len(anchor)==16 and len(original)==3878 and len(transforms)==28
poses={};surfaces={};inputs={}
def prepare(i):
    t=plan['rows'][i]
    s,u=t['s'],t['u']
    assert (F/f'fresh{i}.status').read_text().strip()==(F/f'post_{s}.status').read_text().strip()=='0'
    path=F/f'post_{s}.json'
    post=read(path)
    m=read(F/f'pred_fresh{i}.json',post['files'][str(i)])
    h=read(C/f'pred_fresh{i}.json',m['control'])
    assert all(m[k]==h[k]for k in ['source','points','mesh','slot','s','u','depth','frames','path','held','kernel','wheel'])
    spec=read(C/f'fresh{i}.json',m['source'])
    check(F/'post.py',post['script'])
    check(F/'refit.py',m['script'])
    check(C/'solve.py',spec['script'])
    r=spec['row']
    v=next(v for v in post['rows']if v['u']==u)
    assert r['mesh']==v['mesh']==m['mesh']==anchor[s,u]['mesh'] and r['s']==m['s']==s and r['u']==m['u']==u
    assert v['poses'].keys()==m['poses']['joint'].keys() and spec['orig_cfg']['max_iterations']==8
    assert spec['config']['max_iterations']==32 and m['slot']==r['slot']==i
    assert r['valid']==len(m['frames'])
    x,f,_=co.read_ascii_mesh_ply(check(B/m['path'],m['mesh']))
    surfaces[s,u]=g.sample_mesh_surface(x,f,p.surface_sample_count,g.stable_seed(0,u+':mesh'))
    poses[s,u]=dict(**m['poses'],combined=v['poses'])
    assert len(poses[s,u])==3 and all(m['poses'][k].keys()==r['native']['poses'][k].keys() for k in m['poses'])
    inputs[i]=dict(script=sha(C/'solve.py'),refit=sha(F/'refit.py'),post=sha(path),prediction=m['source'],
        control=m['control'],cache=r['cache'],mesh=m['mesh'],report=r['report'],points=m['points'],dense=post['files'][str(i)])
def work(k):
    (s,u,oid,f),b=k
    label=f'{s}_cam1_all:{oid}:{f}'
    y=refpoints(k[0],b,label)
    res=dict(s=s,u=u,oid=oid,i=int(f),ref=b)
    zero=base.SurfaceMetrics.zero().to_dict()
    for arm,allposes in poses[s,u].items():
        native=False
        def fail(why):return dict(status=why,oa=zero,sg=zero,global_sg=None if native else zero)
        q=allposes.get(f)
        if q is None:
            res[arm]=fail('missing_prediction')
            continue
        x=scene(surfaces[s,u],q)
        seed=g.stable_seed(0,label+':oa')
        try:fit=fast.estimate_proper_similarity(x,y,p,seed)
        except ValueError:
            res[arm]=fail('alignment_failed')
            continue
        if int(f)==0 and arm=='combined':
            assert fit==g.estimate_proper_similarity(x,y,p,seed)
        def metric(T,eps):return fast.surface_metrics(g.apply_similarity(x,T),y,eps,p.nn_chunk_size).to_dict()
        primary=static[s,b] if native else transforms[s,b,'cached']
        res[arm]=dict(status='evaluated',oa=metric(fit.transform,p.oa_threshold_m),
                      sg=metric(primary,p.sg_threshold_m),global_sg=None if native else metric(transforms[s,b,'hybrid_global'],p.sg_threshold_m))
    return res
def ready(s):
    p=F/f'post_{s}.status'
    return p.exists() and p.read_text().strip()=='0'
if __name__=='__main__':
    assert __debug__
    todo={t['i']:t['s']for t in plan['rows'] if not (D/f"score{t['i']}.json").exists()}
    print('waiting',todo,time.ctime(),flush=True)
    start=time.monotonic()
    while todo:
        assert time.monotonic()-start < 14000
        ids=[i for i,s in todo.items()if ready(s)]
        if not ids:
            time.sleep(7)
            continue
        for i in ids:prepare(i)
        with ProcessPoolExecutor(int(sys.argv[1])) as pool:
            for i in ids:
                t=plan['rows'][i];s,u=t['s'],t['u']
                jobs=sorted(k for k in original if k[0][:2]==(s,u))
                assert (not jobs)==(i==4)
                print('begin',s,i,len(jobs),time.ctime(),flush=True)
                out=list(pool.map(work,jobs,chunksize=1))
                file=D/f'score{i}.json'
                save(file,dict(**provenance(__file__),raw=sha(B/'goal23_20261215/paired/sg.json'),
                      slot=i,inputs=inputs[i],kernel=sha(K/'fast.py'),rows=out))
                print('done',i,len(out),sha(file),time.ctime(),flush=True)
                del todo[i]
    print('complete',time.ctime(),flush=True)
