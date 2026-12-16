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
src=B/'goal26_20261215/raw/registered.json'
frozen=load(src,'a0b444073fba9b3e0598949139ac55e8bae9d7ad88b95b2929991cb355b94834')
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

def summary(r):
    v,f,col,X=points(r)
    U,c,d=_orient(X)
    z=(X-c)@U
    m=np.median(abs((abs(z)*2/d).max(1)-1))
    h=np.quantile(z[:,2],[.001,.05,.25,.5,.75,.95,.999])
    t=np.linalg.norm(z,axis=1)
    q=np.quantile(t,[.05,.5,.95])
    return dict(s=r['s'],u=r['u'],mesh=r['hash'],size=d.tolist(),median=float(m),height=h.tolist(),rad=q.tolist(),c=c.tolist(),U=U.tolist(),n=len(r['poses']))
if __name__=='__main__':
    with ProcessPoolExecutor(8)as pool:rows=list(pool.map(summary,frozen['rows']))
    for r in rows:print(r['s'],r['u'][6:11],r['n'],round(r['median'],3),np.round(r['size'],4),np.round(r['rad'],4))
    write(D/'geometry.json',dict(formal=False,seed=0,script=sha(Path(__file__)),wheel=sha(wheel),source=sha(src),rows=rows))
