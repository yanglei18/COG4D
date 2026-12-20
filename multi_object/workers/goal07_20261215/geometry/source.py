"""Load G06 prediction and cached masks/points from the one input stream. No evaluator access."""
from pathlib import Path
import numpy as np,sys,json
D=Path(__file__).resolve().parent;B=D.parents[1];G=B/'goal06_20261215'
M=G/'refit/records';P=M/'final';V=B/'goal02_20261215/visible'
W=next((G/'depth').glob("*.whl"))
sys.path.insert(0,str(W))
from cog4d.io.artifacts import sha256_file as sha
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
read=lambda p:json.loads(p.read_bytes())
bundle=read(M/'bundle.json')
assert sha(W)==bundle['wheel'] and bundle['method']=='G06_depth'
def checked(path,h):
    assert sha(path)==h,path
    return path
def source(s,u,t):
    candidates=[B/'round5/recovered_fg/final'/t['mesh'],B/'goal04_20261215/book/joint.ply',B/'round7/shape/book85.ply',B/'round8/bottle/ref145.ply']
    candidates.extend((G/'shape/projection'/(s+'__'+t['label'])).glob('*.ply'))
    for q in candidates:
        if q.is_file()and sha(q)==t['mesh_sha256']==bundle['files'][t['mesh']]:return q
    raise FileNotFoundError(t['mesh'])
scenes={s:read(checked(P/v['file'],v['sha256']))['tracks']for s,v in bundle['scenes'].items()}
keys=[(s,u)for s in scenes for u in scenes[s]]
def camera_pose(t,q,T):
    R=T[:3,:3]
    return R.T@q['rotation'],(q['translation']-T[:3,3])@R
def observations(s,u,t):
    manifest=read(V/(s+'.json'))
    assert manifest['code']==sha(V/'extract.py')
    cache=manifest['tracks'][u]['cache']
    with np.load(checked(V/s/(u+'.npz'),cache))as z:
        for i in sorted(map(int,t['poses'])):
            if 'x'+str(i)not in z:continue
            x=z['x'+str(i)].astype(float)
            R,c=camera_pose(t,t['poses'][str(i)],z['T'+str(i)])
            yield i,x*t['depth_ratio'],R,c
def cloud(s,u,t,n=32768):
    v,f,_=read_ascii_mesh_ply(source(s,u,t))
    return sample_mesh_surface(v,f,n,stable_seed(0,u))*t['scale']
def basis(x):
    return np.linalg.eigh(np.cov(x.T))[1][:,::-1]
def span(x):
    return np.diff(np.quantile(x,[.01,.99],axis=0),axis=0)[0]
def output(path,m):
    with path.open('x')as f:json.dump(m,f,indent=1,allow_nan=False)
