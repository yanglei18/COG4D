"""Collect existing single-camera predictions and mask supports. No evaluation inputs."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D=Path(__file__).resolve().parent
B=D.parents[1]
sys.path.insert(0,str(B/'goal27_20261215/shape'))
from inspect27 import points,frames,sha,checked,load,write,src,frozen,wheel,_orient
Q=B/'goal08_20261215/geometry/samples'
manifest=load(Q/'inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d')
items={(t['s'],t['u']):t for t in manifest['rows']}
planes={r['s']:np.array(r['n']) for r in manifest['planes']}
raw=B/'goal26_20261215/raw/registered.json'
bridge=load(raw,'a0b444073fba9b3e0598949139ac55e8bae9d7ad88b95b2929991cb355b94834')
source={'history':frozen,'bridge':bridge}
theta=np.arange(96)*np.pi/48
dirs=np.column_stack((np.cos(theta),np.sin(theta)))

def work(job):
    model,r=job
    s,u=r['s'],r['u']
    v,f,col,X=points(r)
    U,c,d=_orient(X)
    z=(X-c)@U
    med=float(np.median(abs((abs(z)*2/d).max(1)-1)))
    row=dict(model=model,s=s,u=u,mesh=r['hash'],med=med,d=d.tolist(),U=U.tolist(),c=c.tolist(),scale=r['scale'],n_poses=len(r['poses']))
    a,b=sorted(d[:2])
    if not (len(r['poses'])>=24 and d[2]<=.45*a and a>=.55*b and (med<=.11 or (d[2]<=.22*a and med<.22))):return row
    it=items[s,u];n=planes[s]
    skip={int(q['frame']) for q in r['models'].values()}
    records=[]
    with np.load(checked(Q/it['file'],it['sha256'])) as cam:
        K=cam['K'].astype(float)
        for i,W,C,y in frames(r,U,c,1.):
            if i in skip or 'u'+str(i) not in cam:continue
            uv=cam['u'+str(i)].astype(float).reshape(-1,2)
            if len(uv)<8 or np.any(uv<2) or np.any(uv>=[1918,1078]):continue
            rays=np.column_stack(((uv+.5)/[1920,1080],np.ones(len(uv))))@K
            xy=rays[:,:2]/rays[:,2:]
            support=(xy@dirs.T).max(axis=0)
            records.append((i,W,C,support))
    if len(records)<24:return row
    i,W,C,h=map(np.asarray,zip(*records))
    path=D/'inputs'/f'{model}_{s}_{u}.npz'
    with path.open('xb') as stream:np.savez_compressed(stream,i=i,W=W,C=C,h=h,n=n,dirs=dirs,d=d)
    row.update(file=str(path.relative_to(D)),sha=sha(path),contours=it['sha256'],exclude=sorted(skip),kept=len(i))
    print(model,s,u, len(i), np.round(d,3), 'n',np.round(np.median(abs(n@W),axis=0),2), 'floor',np.round(np.percentile(abs(W[:,:,2]@n),[10,90]),2),flush=True)
    return row

if __name__=='__main__':
    (D/'inputs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(work,[(m,r) for m,bank in source.items() for r in bank['rows']]))
    write(D/'inputs/inputs.json',dict(rows=rows,src=sha(src),raw=sha(raw),script=sha(Path(__file__)),wheel=sha(wheel),manifest=sha(Q/'inputs.json'),seed=0))
