"""Compute depth consensus and silhouettes exclusively from this trial's predictions."""
from setup import sha,read,D,H
from pathlib import Path
import json,sys,cv2,numpy as np
cv2.setNumThreads(1)
B=Path(sys.argv[1]).resolve()
assert B.parent==D and B.name in ('r1','r2','r3')
def write(p,x):
    with p.open('x')as f:json.dump(x,f,allow_nan=False,indent=1)
def checked(p,h):
    assert sha(p)==h,p
    return p
G=B/'goal06_20261215'
M=G/'geometry/independent'
N=B/'goal10_20261215/match/native'
P=B/'goal17_20261215/rebuild'
E=B/'goal18_20261215/depth'
wheel=next((P.parent/'package').glob('*.whl'))
sys.path.insert(0,str(checked(wheel,'8b5709797a461df43671ed88963ebee70e30f4c31a630f60eaaf88c670f860bf')))
from cog4d.evaluation.geometry import deterministic_point_sample,stable_seed
from cog4d.grounding.static_fusion import fuse_background
from cog4d.grounding.depth_consensus import track_depth_factor
info=read(B/'round3/seven.json')['scenes']
plans=read(B/'goal14_20261215/completion/plan.json')
assert len(plans)==16 and len(info)==7
keys=[(q['scene'],q['uid'])for q in plans]
table={(q['scene'],q['uid']):q for q in plans}
def samples():
    # Fixed support indices from the predeclared input mask manifest, never poses.
    spec=read(checked(H/'goal08_20261215/geometry/samples/inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d'))
    scenes={s:{}for s in info}
    for q in spec['rows']:scenes[q['s']][q['u']]=dict(poses=list(q['hashes']))
    out=B/'goal08_20261215/geometry'
    (out/'samples').mkdir(parents=True)
    fit_src=checked(H/'goal07_20261215/geometry/rays.py','a98c09938d5ae7c9efeb287d956d63939dacdb3660095b303e2ba46914c9338e').read_text()
    script=checked(H/'goal08_20261215/geometry/prepare.py',spec['src']).read_text()
    code=fit_src[fit_src.index('def fit('):fit_src.index('def task(')] +script[script.index('def plane('):script.index("if __name__")]
    code=code.replace("read(load(m['foundation_run_manifest']))","m['foundation_run_manifest']")
    def setup(s,u):
        t=table[s,u];root=B/t['root']
        tr=next(a for a in read(checked(root/'track_manifest.json',t['tracks_sha']))['tracks']if a['track_uid']==u)
        frames=read(root/'geometry_manifest.json')['frames']
        def load(x):return np.load(checked(root/x['path'],x['sha256']))
        K,err=env['fit'](load(frames[0]['local_raw']))
        assert err<.015
        return root,tr['observations'],frames,K,load
    env=dict(D=out,B=B,np=np,cv2=cv2,checked=checked,read=read,sha=sha,scenes=scenes,info=info,setup=setup)
    exec(compile(code,'frozen_ray_contour_kernels','exec'),env)
    planes=[env['plane'](s)for s in info]
    rows=[env['job'](k)for k in keys]
    result=dict(src=spec['src'],project=spec['project'],source=spec['source'],rays=spec['rays'],rows=rows,planes=planes,seed=0,wrapper=sha(Path(__file__)))
    write(out/'samples/inputs.json',result)
def depth():
    aux=[[read(base/m/'lock.json')for m in modes]for base,modes in [(G/'depth',['independent','pi3x']),(E,['moge','pi3x'])]]
    for src,base in zip(aux,[G/'depth',E]):
        for x in src:
            assert x['seed']==0 and x['script']==sha(base/'extract.py')
            assert sum(map(len,x['records'].values()))==102
    lut=np.load(checked(P/'idx.npy',read(P/'preparation.json')['idx']))
    ref=H/'goal04_20261215/final/separate'
    index=read(checked(ref/'index.json','3ff52ab2768ecd010eb8cf518f997a7b7a01301cbb043f7d12f0859ade9fdbc0'))
    old={};native={}
    for s,e in sorted(info.items()):
        root=B/'round3/runs'/e['run']/'run'
        g=read(checked(root/'geometry_manifest.json',e['geometry_manifest']))['frames']
        meta=g[0];X=np.array([f['t_world_from_camera']for f in g],float)
        desc=read(checked(root/'full_run_manifest.json',e['manifest_hash']))['foundation_run_manifest']
        link=desc['decomposition_manifest']
        q=read(checked(root/link['path'],link['sha256']))['frames'][0]
        def load(x):return np.load(checked(root/x['path'],x['sha256']))
        base=load(meta['local_raw']);keep=~load(q['background_exclusion']);conf=load(meta['confidence_probability'])
        h=read(M/'lock.json')['scenes'][s]['hash']
        with np.load(checked(M/(s+'.npz'),h))as z:ind=z['xyz']
        m=read(N/'lock.json')['scenes'][s]
        with np.load(checked(N/(s+'.npz'),m['hash']))as z:
            cam=z['T'].astype(float)
            local=z['xyz'][0].reshape(-1,3)[lut]
        ratio=float(np.median(base[keep,2]/local[keep,2]))
        cloud,scale=fuse_background(local,ind,keep,cam[0])
        seed=stable_seed(0,s+'_cam1_all:static')
        fused=deterministic_point_sample(cloud,10000,seed)
        global0=fuse_background(base,ind,keep,X[0])[0].astype('f4')
        background=deterministic_point_sample(global0[(keep&(conf>.1))[keep]],10000,seed)
        file=E/(s+'.npz')
        with file.open('xb')as f:np.savez(f,T=cam,X=X,fused=fused,hybrid_global=background)
        r=index['scenes'][s]
        eligibility={u:set(t['poses'])for u,t in read(checked(ref/r['file'],r['sha256']))['tracks'].items()}
        reports=[]
        for j,pair in enumerate(aux):
            tracks={}
            for u in eligibility:
                evidence=[]
                for a,b in zip(*(v['records'][s]for v in pair),strict=True):
                    assert a['i']==b['i'] and a['background']==b['background'] and a['points']==b['points']
                    if j==0 and str(a['i'])not in eligibility[u]:continue
                    if u not in a['tracks']or u not in b['tracks']:continue
                    assert a['tracks'][u]['mask']==b['tracks'][u]['mask']
                    evidence.append([a['tracks'][u]['log_delta'],b['tracks'][u]['log_delta']])
                if j==0:
                    v=np.array([np.median([0.,*x])for x in evidence])
                    med=np.median(v) if len(v)else 0.
                    factor=float(np.clip(np.exp(med),.8,1.25)) if len(v)>=5 and (v*med>0).sum()*3>=len(v)*2 else 1.
                else:factor=track_depth_factor(evidence)
                tracks[u]=dict(factor=factor,n=len(evidence),evidence=evidence)
            reports.append(tracks)
        old[s]=dict(tracks=reports[0])
        native[s]=dict(tracks=reports[1],ratio=ratio,moge_scale=scale,seed=seed,mono=h,hash=sha(file),input=m['hash'])
        print('depth',s,ratio,len(reports[0]),flush=True)
    write(G/'depth/frozen.json',dict(scenes=old,seed=0,script=sha(Path(__file__))))
    write(E/'lock.json',dict(scenes=native,seed=0,code=sha(Path(__file__)),wheel=sha(wheel),video=sha(N/'lock.json')))
if __name__=='__main__':dict(samples=samples,depth=depth)[sys.argv[2]]()
