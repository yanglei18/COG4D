"""G04. Estimate a common residual field using previously grounded cam1 points only."""
from pathlib import Path
import json,numpy as np,platform,scipy
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates
from cog4d.io.artifacts import sha256_file as sha
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
D=Path(__file__).resolve().parent
B=D.parents[1]
P=B/'goal03_20261215/completion/combined'
V=B/'goal02_20261215/visible'
s='multi_obj_ball'
load=lambda p:json.loads(p.read_bytes())
entry=load(P/'index.json')['scenes'][s]
assert sha(P/entry['file'])==entry['sha256']
(u,t),=[(u,t) for u,t in load(P/entry['file'])['tracks'].items() if t['label']=='book']
prior=load(B/'goal_20261215/thickness/heights.json')
scale=t['scale']
mesh=B/'round7/shape/book85.ply'
assert sha(mesh)==prior['mesh']==t['mesh_sha256']
v,f,c=read_ascii_mesh_ply(mesh)
A=np.array(prior['basis'])
X=v@A*scale
dims=np.ptp(np.quantile(X,[.005,.995],axis=0),axis=0)
h,w,l=dims
cache=V/s/(u+'.npz')
assert sha(cache)==load(V/(s+'.json'))['tracks'][u]['cache']
obs={}
with np.load(cache,allow_pickle=False) as z:
    for i,p in t['poses'].items():
        if 'T'+i not in z:continue
        T=z['T'+i];x=z['x'+i]
        y=x[np.isfinite(x).all(1)&(x[:,2]>0)]@T[:3,:3].T+T[:3,3]
        obs[int(i)]=(y-p['translation'])@p['rotation']@A
train=[i for i in sorted(obs) if not (i//10)%2]
valid=[i for i in sorted(obs) if (i//10)%2]
assert len(train)>=30 and len(valid)>=30
# Normalize the two most supported faces to the same orientation, with the
# width as the first in-plane axis. Use one vote per frame and grid cell.
def field(axis,sign,spans,grid,slab):
    other=[1,2-axis]
    size=np.asarray(grid)
    def togrid(x):return (x[:,other]/spans+.5)*size
    def binning(x,n):
        ij=np.floor(togrid(x)).astype(int)
        depth=sign*x[:,axis]
        mask=(ij>=0).all(1)&(ij<size).all(1)&(depth>slab[0])&(depth<slab[1])
        d=depth[mask];r=ij[mask]
        z=np.full(grid,np.nan)
        for a,b in np.ndindex(grid):
            q=d[(r[:,0]==a)&(r[:,1]==b)]
            if len(q)>=n:z[a,b]=np.median(q)
        return z
    src=binning(X,8)
    points=np.array([binning(obs[i],6) for i in train])
    N=np.isfinite(points).sum(0)
    ok=(N>=len(train)*.4)&np.isfinite(src)
    shift=np.zeros(grid)
    shift[ok]=np.nanmedian(points[:,ok],axis=0)-src[ok]
    # Distributed support and bounded translation keep unsupported regions fixed.
    weight=ok.astype(float)
    delta=gaussian_filter(shift,1,mode='nearest')/np.maximum(.5,gaussian_filter(weight,1,mode='nearest'))
    delta=np.clip(delta,-.25*h,.25*h)
    move=sign*map_coordinates(delta,(togrid(X)-.5).T,order=1,mode='nearest')
    return move,dict(valid=int(ok.sum()),cells=int(ok.size),support=N.tolist(),shift=delta.tolist())
def near(x):
    return (abs(x[:,0])<.30*h)&(x[:,2]<-.38*l)&(abs(x[:,1])<.42*w)
def cover(x):
    return (x[:,0]>.1*h)&(x[:,0]<.9*h)&(abs(x[:,1])<.46*w)&(abs(x[:,2])<.44*l)
top,high=field(0,1,[w,l],(9,12),[.10*h,.90*h])
end,rim=field(2,-1,[.84*w,.6*h],(9,1),[.38*l,.62*l])
# A smooth shear moves the two shells together. A height change never changes
# thickness. Attenuate the end-face residual towards the spine.
end*=np.clip(-X[:,2]/(.42*l),0.,1.)*np.clip(1.-3.*(np.abs(X[:,0])/h-.25),.25,1.)
def normals(a):
    x,y,z=a.astype(float)[f].transpose(1,0,2)
    return np.cross(y-x,z-x)
N=normals(v)
records={}
for name in ['base','height','edge','joint']:
    q=X.copy()
    if name in ('height','joint'):q[:,0]+=top
    if name in ('edge','joint'):q[:,2]+=end
    file=mesh
    if name!='base':
        file=D/(name+'.ply')
        assert not file.exists()
        write_mesh_ply(file,(q@A.T/scale).astype('f4'),f,c)
    a,b,_=read_ascii_mesh_ply(file)
    assert np.array_equal(b,f)
    dots=(normals(a)*N).sum(1)
    tree=cKDTree(sample_mesh_surface(a,b,131072,stable_seed(0,u+':input_validation'))@A*scale)
    err=[]
    for i in valid:
        x=obs[i]
        d=tree.query(x)[0]
        def trim(y):return float(np.sort(y)[:int(.90*len(y))].mean()) if len(y)>=12 else None
        err.append([trim(d),trim(d[cover(x)]),trim(d[near(x)])])
    errors=np.asarray(err,dtype=float)
    med=np.nanmedian(errors,axis=0)
    if name=='base':base=errors;old=med
    wins=(errors<base).sum(0)
    gate=bool(med[0]<.95*old[0] and 3*wins[0]>=2*len(valid) and med[1]<old[1] and med[2]<old[2] and np.all(dots>0))
    records[name]=dict(mesh=sha(file),path=str(file.relative_to(B)),wins=wins.tolist(),median=med.tolist(),values=err,gate=gate,flips=int((dots<=0).sum()))
    print(name,med,wins,gate,records[name]['flips'],flush=True)
# Only the joint field is a shipping candidate. Height and edge are ablations.
pick='joint' if records['joint']['gate'] else 'base'
with (D/'decision.json').open('x') as out:
    json.dump(dict(train=train,valid=valid,scene=s,uid=u,top=high,rim=rim,variants=records,choice=pick,parent=entry['sha256'],cache=sha(cache),mesh=sha(mesh),prior=sha(B/'goal_20261215/thickness/heights.json'),script=sha(Path(__file__)),env=[platform.python_version(),np.__version__,scipy.__version__]),out,allow_nan=False,indent=1)
