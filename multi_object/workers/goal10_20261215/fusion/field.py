"""Canonical point-map fusion from the locked single RGB stream and G09 predictions."""
import json,tarfile,hashlib,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates

ROOT=Path(__file__).resolve().parent
G9=ROOT.parents[1]/'goal09_20261215'
sys.path.insert(0,str(G9/'shape'))
from shape import (source,sha,read,checked,output,observations,stable_seed,
                   read_ascii_mesh_ply,sample_mesh_surface,write_mesh_ply)

def inputs():
    path=G9/'package/anchor'
    bundle=read(path/'bundle.json')
    assert bundle['archive']=='fbb81762763de6f90dfd7a7a430a69cdcb7f5c0c2e9fb1dc3a56cc596f9c2499'
    tracks={}
    with tarfile.open(checked(path/'COG4D-G09-MultiObject.tar.gz',bundle['archive'])) as tar:
        for s,item in bundle['scenes'].items():
            raw=tar.extractfile('final/'+item['file']).read()
            assert hashlib.sha256(raw).hexdigest()==item['sha256']
            for u,t in json.loads(raw)['tracks'].items():
                assert sha(source[s,u])==t['mesh_sha256']==bundle['files'][t['mesh']]
                tracks[s,u]=t
    assert len(tracks)==16 and sum(len(t['poses']) for t in tracks.values())==1942
    return bundle,tracks

def warp(samples,views,spacing=.055):
    # Grid in units of longest mesh extent. Match each input point to the prior surface.
    tree=cKDTree(samples)
    start=samples.min(0)-5*spacing
    size=tuple(np.ceil((samples.max(0)-start)/spacing+6).astype(int))
    total=np.zeros(size+(4,))
    kept=[]
    for x in views:
        d,j=tree.query(x)
        valid=d<.09
        if valid.mean()<.55:continue
        y=samples[j[valid]]
        delta=x[valid]-y
        # Suppress global translation bias within each frame.
        delta-=np.median(delta,axis=0)
        valid=np.linalg.norm(delta,axis=1)<.065
        y=y[valid];delta=delta[valid]
        if len(y)<256:continue
        w=1/(1+(np.linalg.norm(delta,axis=1)/.032)**2)
        ids=tuple(np.rint((y-start)/spacing).astype(int).T)
        acc=np.zeros_like(total)
        np.add.at(acc,ids,np.c_[delta*w[:,None],w])
        # Cap votes from oblique or oversampled surface patches in each frame.
        total+=acc/np.maximum(acc[...,3:]/4,1)
        kept.append(len(y))
    if len(kept)<10:return None
    smooth=gaussian_filter(total,sigma=(.85,.85,.85,0),truncate=3)
    field=smooth[...,:3]/(smooth[...,3:]+.055*len(kept))
    # Bound the Lipschitz constant of the piecewise trilinear displacement.
    bound=np.linalg.norm([np.linalg.norm(np.diff(field,axis=k),axis=3).max()/spacing for k in range(3)])
    field*=min(1.,.55/max(bound,1e-12))
    def apply(x):
        ijk=((x-start)/spacing).T
        return x+np.stack([map_coordinates(field[...,j],ijk,order=1,mode='nearest') for j in range(3)],1)
    return apply,dict(frames=len(kept),points=sum(kept),gradient_bound=float(min(bound,.55)))

def evidence(key,t,xyz):
    s,u=key
    extent=np.max(np.ptp(xyz,axis=0))
    train,test=[],[]
    for i,x,R,b in observations(s,u,t):
        if len(x)<512:continue
        a=(x[:2048]-b)@R/(extent*t['scale'])
        (test if (i//10)%3==1 else train).append(a)
    return extent,train,test

def job(pair):
    key,t=pair;s,u=key
    row=dict(s=s,u=u,label=t['label'],mesh=t['mesh_sha256'],scale=t['scale'])
    v,f,col=read_ascii_mesh_ply(source[key])
    x=sample_mesh_surface(v,f,65536,stable_seed(0,u))
    L,train,test=evidence(key,t,x)
    if len(train)<12 or len(test)<8:return row
    x=x/L
    result=warp(x,train)
    if result is None:return row
    apply,stats=result
    y=apply(x)
    def loss(z):
        tree=cKDTree(z)
        return np.asarray([np.minimum(tree.query(a)[0],.06).mean() for a in test])
    before=loss(x);after=loss(y)
    gain=float(np.median(1-after/before))
    wins=float(np.mean(after<before))
    displacement=np.linalg.norm(y-x,axis=1)
    accept=gain>.01 and wins>=.65
    print(s,t['label'],len(train),len(test),stats['frames'],round(gain,4),round(wins,3),round(float(displacement.max()),5),accept,flush=True)
    row.update(stats,held_gain=gain,held_wins=wins,held=np.c_[before,after].tolist(),extent=float(L),max_shift=float(displacement.max()))
    if accept:
        path=ROOT/'field'/(s+'_'+u+'.ply')
        write_mesh_ply(path,apply(v.astype(float)/L)*L,f,col)
        row.update(file=path.name,sha256=sha(path))
    return row

def freeze(name,rows,bundle,script):
    files={s:sha(ROOT.parents[1]/'goal02_20261215/visible'/(s+'.json')) for s in bundle['scenes']}
    output(ROOT/name/'lock.json',dict(method=name,parent=bundle['lock'],archive=bundle['archive'],
        source=sha(Path(__file__)),loader=sha(G9/'shape/shape.py'),script=sha(Path(script)),seed=0,rows=rows,visible=files))

if __name__=='__main__':
    bundle,tracks=inputs()
    (ROOT/'field').mkdir()
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(job,tracks.items()))
    freeze('field',rows,bundle,__file__)
