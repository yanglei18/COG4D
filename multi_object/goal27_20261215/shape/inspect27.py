"""Register cached independent SAM3D meshes to calibrated cam1 predictions. Inputs here are RGB derivatives only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,hashlib,json,platform
import numpy as np
D=Path(__file__).resolve().parent
B=D.parents[1];T=B/'goal21_20261215/transfer';K=B/'goal26_20261215/release/installed'
sys.path[:0]=[str(K),str(T)]
from cog4d.completion.registration import align_completions
from cog4d.evaluation.geometry import stable_seed, sample_mesh_surface
from cog4d.io.mesh import read_ascii_mesh_ply
from cog4d.io import safe_artifact_path
def sha(f):
    with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def checked(f,h):
    assert sha(f)==h,f
    return f
def load(f,h):return json.loads(checked(f,h).read_bytes())
def write(f,d):
    with f.open('x')as fp:json.dump(d,fp,allow_nan=False)
    print(f.name,sha(f),flush=True)
wheel=checked(next(K.parent.glob('*.whl')),'c1f472882f7ca722ff77d0bdcf38cae87e2d19166df253225022126fdb44f69e')
assert Path(sys.modules[read_ascii_mesh_ply.__module__].__file__).is_relative_to(K)
src=B/'goal26_20261215/shapes/registered.json'
frozen=load(src,'c84c0f5dd8a870bb993a20ac0a2101e169fc0e53d7716cf5292c2acf7c6cb84e')
from cog4d.grounding.footprint import _orient
from cog4d.io.mesh import write_mesh_ply
def points(r):
    v,f,col=read_ascii_mesh_ply(checked(B/r['mesh'],r['hash']))
    X=sample_mesh_surface(v,f,65536,stable_seed(0,r['u']))*r['scale']
    return v,f,col,X
def frames(r,U,c,R):
    with np.load(checked(B/r['visible'],r['cache']))as cache:
        for fid,q in sorted(r['poses'].items()):
            i=int(fid); xx='x'+str(i)
            if xx not in cache:continue
            T=cache['T'+str(i)].astype(float)
            M=np.array(q['rotation']); t=np.array(q['translation'])
            W=T[:3,:3].T@M@U
            C=T[:3,:3].T@(M@c+t-T[:3,3])/R
            y=cache[xx].astype(float)*r['factor']/R
            if len(y)>=512:yield i,W,C,y
def basis(x):return np.linalg.eigh(np.cov(x.T))[1][:,::-1]
def shape(x):
    A=basis(x)
    A[:,0]*=np.sign(np.median(x@A[:,0])-np.mean(x@A[:,0]))
    m=x@A[:,0]; r=np.ptp(x@A[:,1]); p=x[m<m.min()+.25*np.ptp(m)]
    if np.ptp(m)/r<1.6 or len(p)>.12*len(x) or np.ptp(p@A[:,1])>.3*r:return
    body=x[m>m.max()-r];h=basis(body)[:,2];h*=np.sign(np.mean(body@h)-np.median(body@h))
    for k in range(3):
        a=A[:,0]-h*(h@A[:,0]);a/=np.linalg.norm(a)
        U=np.column_stack([a,np.cross(h,a),h])
        l,g=np.quantile(body@U,[.002,.998],axis=0)
        center=U@((l+g)/2);z=(x-center)@U
        if k==2:break
        floor=x[np.linalg.norm(z[:,:2],axis=1)<.36*r]
        if len(floor)<300:return
        h=basis(floor)[:,2]*np.sign(basis(floor)[:,2]@h)
    if g[2]-l[2]>.6*r:return
    # Fix origin on the middle plane of the main vessel. Leave extension attachment continuous.
    return U,center,g-l
def normal_check(v,f,a):
    def normals(v):
        p,q,r=v[f].astype(float).transpose(1,0,2)
        return np.cross(q-p,r-p)
    n,m=normals(v),normals(a)
    ok=np.linalg.norm(n,axis=1)>1e-13
    ratios=np.sum(m[ok]*n[ok],axis=1)/np.sum(n[ok]**2,axis=1)
    assert np.min(ratios)>0
    return float(np.min(ratios))


def work(r):
    v,f,col,X=points(r)
    U,c,d=_orient(X)
    z=(X-c)@U
    med=float(np.median(abs((abs(z)*2/d).max(1)-1)))
    narrow=d[2]<=.22*d[1]and d[1]>=.55*d[0]and med<.22 and len(r['poses'])>=24
    out=dict(s=r['s'],u=r['u'],n=len(v),med=med,d=d.tolist())
    result=shape(X)
    if result is not None and len(r['poses'])>=24:
        U,c,d=result
        R=np.mean(d[:2])/2
        z=(X-c)@U/R
        rho=np.linalg.norm(z[:,:2],axis=1)
        edges=np.linspace(z[:,2].min(),z[:,2].max(),13)
        def one(y):
            rr=np.linalg.norm(y[:,:2],axis=1)
            bins=[rr[(y[:,2]>=a)&(y[:,2]<b)&(y[:,0]>-.8)] for a,b in zip(edges,edges[1:])]
            return [[len(m)]+(np.quantile(m,[.1,.5,.9,.98]).tolist() if len(m)>50 else [0]*4)for m in bins]
        rays=[]
        for i,W,C,y in frames(r,U,c,R):
            rays.append((y[::8]-C)@W)
        out.update(kind='vessel',radial=one(z),R=R,edges=edges.tolist(),visible=one(np.vstack(rays)))
    elif narrow:
        xx=z[:,:2]*2/d[:2];zz=z[:,2]
        groups=[zz[(xx[:,0]>=a)&(xx[:,0]<a+.2)&(abs(xx[:,1])<.7)]for a in np.arange(-1,.99,.2)]
        m=[np.quantile(g,[.05,.25,.5,.75,.95]).tolist() for g in groups]
        p=np.vstack([(y[::12]-C)@W for i,W,C,y in frames(r,U,c,1)])
        out.update(kind='thin',profile=m,median=np.quantile(p[:,2],[.05,.15,.25,.5,.75,.85,.95]).tolist(),sample=np.quantile(zz,[.05,.15,.25,.5,.75,.85,.95]).tolist())
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(8)as pool:rows=list(pool.map(work,frozen['rows']))
    write(D/'geometry.json',dict(code=sha(Path(__file__)),wheel=sha(wheel),source=sha(src),rows=rows))
