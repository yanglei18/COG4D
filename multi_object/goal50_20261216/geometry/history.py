"""Bind the pinned G11-G14 kernels to a single independently inferred trial."""
from setup import D,H,sha,read,rel
from pathlib import Path
import sys, json
B=Path(sys.argv[1]).resolve()
assert B.parent==D and B.name in ('r1','r2','r3')
hashes={
'11/shape/predict.py':'5109dac34d4fa5ce3f5384aa10b49dc1f5eff02f5d3d403a04a4ae2232f04f98',
'11/shape/profile_fit.py':'fccbc8ec61c2a323363e09594a69ced2d96c4ac02756fdea82bc5f1332239cb7',
'12/body/fit.py':'b0db4bd49d392bc2d70f8fbd6aaba3637291b0562e1df13ff15471d1fda517d4',
'13/shape/section.py':'b7f121e7227120dfa524880713c491bc53f342363c8ad0d53ea1691f92578925',
'14/selection/choose.py':'9e60c028b7a6d97d8c8ac1401369ee85e6a3cbe6ce424d9b9cf8d152cfdbd32d',
'14/transfer_field/choose.py':'582909d82ea1f47bd0532305fba7732bb494536ee43da147599bfb1905084b02',
'14/transfer_full/choose.py':'b54d66da74491fe73c12dc0338b780022f9897262097c328440991e9f2f8b84d'}
stages=['10/fusion/field','11/shape/joint','12/body/joint','13/shape/section']
def prepare():
    policy=H/rel('14/package/fallback/verified.json')
    assert sha(policy)=='dc269817447e88895c1e08f5cbf470d37a9486a828e24d02729aed06dd00c5c9'
    # Historical frozen branch selection only. No geometry or estimated transforms.
    rule=[{k:r[k]for k in ('scene','uid','kind')}for r in read(policy)['verified']]
    assert len(rule)==16
    wheel=next((H/rel('14/package/candidate')).glob('*.whl'))
    assert sha(wheel)=='3c5d65622a714cc08c0ab5500516e8c9c25f2220c2b03761c980a512274aa267'
    for k,h in hashes.items():
        f=H/rel(k);out=B/rel(k)
        assert sha(f)==h
        src=f.read_text()
        if k.startswith('14'):
            src=src.replace("(D.parent/'package/candidate')", "Path("+repr(str(wheel.parent))+")")
            src=src[:src.index('index=read(')]+"""
tracks={(t['s'],t['u']):t for t in read(B/'g09.json')['rows']}
meshes={k:check(B/t['path'],t['mesh'])for k,t in tracks.items()}
stages=[(s,sha(B/s/'lock.json'))for s in """+repr([str(rel(v))for v in stages])+"""]
"""+src[src.index('for folder,h in stages:'):]
            src=src.replace("read(check(C/'plan.json','ed80616e44c34a690ed42610f4470f60f9befdc7cbbc65b60f6fe56b533816f9'))","read(C/'plan.json')")
            src=src.replace("read(check(D.parent/'package/fallback/verified.json','dc269817447e88895c1e08f5cbf470d37a9486a828e24d02729aed06dd00c5c9'))","dict(verified="+repr(rule)+")")
            src=src.replace("sha(D.parent/'package/fallback/verified.json')",repr(sha(policy)))
            for p,old in [("D.parent/'selection/lock.json'",'327ccdce36c29310b806a8b341833ee67f7dac5be7758ed46737ecbb9ba2e77a'),("F/'lock.json'",'25d7a8e7233ad117c16d204702b8b36a7e3a5e2fdf11e2786f9bcafb404c4694'),("Q/'inputs.json'",'d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d')]:
                src=src.replace(f"read(check({p},'{old}'))",f"read({p})")
        compile(src,str(out),'exec')
        out.parent.mkdir(exist_ok=True,parents=True)
        if out.exists():assert out.read_text()==src
        else:
            with out.open('x')as g:g.write(src)
    print('verified kernels:',len(hashes))
def assemble():
    rows=read(B/'g09.json')['rows']
    data={(r['s'],r['u']):r for r in rows}
    for name in [*stages,'14/transfer_full']:
        root=B/rel(name)
        lock=read(root/'lock.json')
        for r in lock.get('rows',lock.get('overrides')):
            a=data[r['s'],r['u']]
            assert r.get('mesh',r.get('old'))==a['mesh']
            if 'file'in r:
                path=root/r['file']
                assert sha(path)==r['sha256']
                a.update(mesh=r['sha256'],path=str(path.relative_to(B)))
    assert len(data)==16
    for a in rows:
        a.update(i=a['index'],factor=a['depth_ratio'])
        assert sha(B/a['path'])==a['mesh']
    with (B/'history.json').open('x')as f:json.dump(dict(rows=rows,sources=hashes),f,allow_nan=False)
if __name__=='__main__':dict(prepare=prepare,assemble=assemble)[sys.argv[2]]()
