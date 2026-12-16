"""Prediction-only. Compare complete alternative shapes in the same cam1-derived track."""
from pathlib import Path
import hashlib,sys,json
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D=Path(__file__).resolve().parent
B=D.parents[1]
C=D.parent/'completion'
M=B/'goal10_20261215/base/final'
V=B/'goal02_20261215/visible'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,h):
 assert sha(p)==h,p
 return p
def read(p):return json.loads(p.read_bytes())
wheel=check(next((D.parent/'package/candidate').glob('*.whl')),'3c5d65622a714cc08c0ab5500516e8c9c25f2220c2b03761c980a512274aa267')
sys.path.insert(0,str(wheel))
from cog4d.completion.registration import align_completions
from cog4d.completion.projected import select_projected_shape
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.grounding.surface_refinement import refine_surface
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
index=read(check(M/'index.json','4e7f611c9ea922962ff142cb9f80b77322c5e49605e50dbc74fc156023b153ed'))['scenes']
tracks={}
for s,q in index.items():
 for u,t in read(check(M/q['file'],q['sha256']))['tracks'].items():
  tracks[s,u]=t
meshes={k:check(M/t['mesh'],t['mesh_sha256']) for k,t in tracks.items()}
stages=[
 ('goal10_20261215/fusion/field','969c2673b6b93d62590ce547bc3e00074734544a20a546083ce1446454998aff'),
 ('goal11_20261215/shape/joint','231fa18b58724f4de8ef60102b28a3ca05b925d22f41415f2f179acda1198f89'),
 ('goal12_20261215/body/joint','dabce38eac7f64a3cd04885b29619f6a8b1552ad37f60ef30e4daf25a6ac9ef0'),
 ('goal13_20261215/shape/section','a46734f0b779abf5b31a96aaed62f247ce1b7959daefe3229782e16c1f27ccfd')]
for folder,h in stages:
 a=read(check(B/folder/'lock.json',h))
 for r in a.get('rows',a.get('overrides')):
  k=r['s'],r['u']
  assert sha(meshes[k])==r.get('mesh',r.get('old')) and (folder==stages[1][0] or tracks[k]['scale']==r['scale'])
  if 'file'in r:meshes[k]=check(B/folder/r['file'],r['sha256'])
plan=read(check(C/'plan.json','ed80616e44c34a690ed42610f4470f60f9befdc7cbbc65b60f6fe56b533816f9'))
assert set(tracks)=={(t['scene'],t['uid'])for t in plan}and len(plan)==16
policy=read(check(D.parent/'package/fallback/verified.json','dc269817447e88895c1e08f5cbf470d37a9486a828e24d02729aed06dd00c5c9'))
rule={(v['scene'],v['uid']):v['kind']for v in policy['verified']}
assert len(rule)==16 and list(rule.values()).count('proposal')==4
prev=read(check(D.parent/'selection/lock.json','327ccdce36c29310b806a8b341833ee67f7dac5be7758ed46737ecbb9ba2e77a'))
assert prev['wheel']==sha(wheel) and prev['parent']==stages[-1][1]
from cog4d.grounding.handle_refinement import refine_handle
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
import shutil
F=D.parent/'transfer_field'
field=read(check(F/'lock.json','25d7a8e7233ad117c16d204702b8b36a7e3a5e2fdf11e2786f9bcafb404c4694'))
previous={(r['s'],r['u']):r for r in field['rows']}
Q=B/'goal08_20261215/geometry/samples'
cache=read(check(Q/'inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d'))
contours={(r['s'],r['u']):r for r in cache['rows']}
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

def body(s,u,t,v,f,frames):
    X=sample_mesh_surface(v,f,65536,stable_seed(0,u))*t['scale']
    U,c,d=shape(X);R=np.mean(d[:2])/2
    z=(X-c)@U/R
    assert np.max(abs(d[:2]/R-2))<.1
    span=np.linalg.norm(z[:,:2],axis=1)
    floor=z[span<.8];rho=np.linalg.norm(floor[:,:2],axis=1)
    # Fit the low-frequency radial deformation, leaving all thickness and both sides intact.
    bins=np.linspace(0,.8,9)
    mids=(bins[1:]+bins[:-1])/2
    height=np.array([np.median(floor[(rho>=l)&(rho<h),2]) for l,h in zip(bins,bins[1:])])
    assert np.max(abs(np.diff(height)))<.15
    target=np.median(floor[(rho>=.55)&(rho<.8),2])
    def flatten(points):
        r=np.linalg.norm(points[:,:2],axis=1)
        w=np.clip((.9-r)/.18,0,1)
        return w*w*(3-2*w)*(target-np.interp(r,mids,height))
    # Exclude the long extension using its measured principal direction.
    hull=z[(z[:,0]>-.98)&(span<1.06)]
    hull=hull[ConvexHull(hull).vertices]

    theta=2*np.pi*np.arange(64)/64
    axes=np.c_[np.cos(theta),np.sin(theta)]
    def uv(p):return p[:,:2]/p[:,2:]
    rows=[]
    for i,A,b,rays in frames:
        W=A@U;C=(A@c+b)/R;obs=uv(rays)
        # Only supporting lines facing away from the handle are reliable. Remove
        # translation by pairing opposing lines after clipping the handle.
        proj=uv(C+hull@W.T);mid=uv(C[None,:])[0]
        h=uv((C-W[:,0])[None,:])[0]-mid;h/=np.linalg.norm(h)
        tag=(obs-mid)@h*C[2]
        visible=obs[tag<1.04]
        if len(visible)<256:continue
        bound=np.max(visible@axes.T,axis=0)
        normal=np.c_[axes,-bound]
        mask=(np.abs(axes@h)<.78)&(np.abs((proj@axes.T).max(0)-bound)*C[2]<.25)
        if mask.sum()<16:continue
        L=normal[mask]@W
        hit=hull[np.argmax(hull@L.T,axis=0)]
        J=np.stack([np.sum(hit[:,:2]*L[:,:2],axis=1),hit[:,2]*L[:,2]],axis=1)
        base=np.sum(hit*L,axis=1)+normal[mask]@C
        M=np.eye(len(base))-axes[mask]@np.linalg.pinv(axes[mask])
        rows.append((i,J,base,M,h,C,W,bound,mask))
    A=np.concatenate([M@J for i,J,_,M,*_ in rows if (i//10)%3!=1])
    b=np.concatenate([M@base for i,J,base,M,*_ in rows if (i//10)%3!=1])
    delta=least_squares(lambda d:np.r_[(A@d+b)/.025,d/[.04,.12]],np.zeros(2),bounds=([-.12,-.35],[.12,.35]),loss='soft_l1').x
    train,held=[],[]
    for i,J,base,M,h,C,W,bound,mask in rows:
        def err(q):
            edges=np.max(uv(C+(hull*[1+q[0],1+q[0],1+q[1]])@W.T)@axes[mask].T,axis=0)
            return np.median(np.abs(M@(edges-bound[mask])))*C[2]
        (held if (i//10)%3==1 else train).append([int(i),err([0,0]),err(delta)])
    print('height',height,'target',target,'delta',delta,'train,held',np.median(train,0),np.median(held,0),flush=True)
    assert min(len(train),len(held))>=30
    xyz=(v.astype(float)*t['scale']-c)@U/R
    q=xyz.copy();q[:,2]+=flatten(q)
    w=np.clip((1.53+q[:,0])/.5,0,1)
    q+=w[:,None]*[delta[0],delta[0],delta[1]]*q
    result=v.astype(float)+(q-xyz)@U.T*R/t['scale']
    return result,dict(delta=delta.tolist(),train=len(train),held=len(held),median_held=np.median(held,0).tolist())
def work(x):
 s,u=x['scene'],x['uid'];t=tracks[s,u];scale=t['scale']
 row=previous[s,u]
 if 'file' not in row:return row
 assert row['old']==sha(meshes[s,u])
 source=check(F/row['file'],row['sha256'])
 path=D/row['file']
 v,f,col=read_ascii_mesh_ply(source)
 X=sample_mesh_surface(v,f,65536,stable_seed(0,u))
 res=shape(X*scale)
 if res is None:
  shutil.copyfile(source,path)
  return row
 U,c,d=res
 R=np.mean(d[:2])/2
 record=contours[s,u]
 frames=[]
 with np.load(check(Q/record['file'],record['sha256']))as cam, np.load(check(V/s/(u+'.npz'),row['cache']))as z:
  for i in sorted(map(int,t['poses'])):
   if 'x'+str(i)not in z or 'u'+str(i)not in cam:continue
   T=z['T'+str(i)];A=T[:3,:3];pose=t['poses'][str(i)]
   uv=cam['u'+str(i)]
   rays=np.column_stack(((uv+.5)/[1920,1080],np.ones(len(uv))))@cam['K']
   frames.append((i,A.T@np.array(pose['rotation']),(np.array(pose['translation'])-T[:3,3])@A,rays))
 obs=[(i,A@U,(A@c+b)/R,rays) for i,A,b,rays in frames]
 fit=refine_handle(v,X,scale,U,c,R,obs)
 print(s,u,d/R,len(frames),fit is not None,flush=True)
 row['vessel']=dict(before=row['sha256'])
 if fit is not None:
  handle=D/('grip_'+row['file'])
  write_mesh_ply(handle,fit.vertices,f,col)
  vv,ff,cc=read_ascii_mesh_ply(handle)
  assert np.array_equal(ff,f)and np.array_equal(cc,col)
  row['vessel'].update(handle=sha(handle),ratios=fit.scales.tolist(),min_dot=normal_check(v,f,vv))
  try:
   a,report=body(s,u,t,vv,f,frames)
   report['dot']=normal_check(vv,f,a);row['vessel']['body']=report
  except (AssertionError,TypeError,ValueError) as err:
   row['vessel']['unsupported']=repr(err);a=vv
  write_mesh_ply(path,a,f,col)
  vv,ff,cc=read_ascii_mesh_ply(path)
  assert np.array_equal(ff,f)and np.array_equal(cc,col) and np.isfinite(vv).all()
  row['vessel']['final_dot']=normal_check(v,f,vv)
  row['sha256']=sha(path)
  print(row['vessel'],flush=True)
 else:shutil.copyfile(source,path)
 return row
if __name__=='__main__':
 assert not (D/'lock.json').exists()
 with ProcessPoolExecutor(4) as pool:rows=list(pool.map(work,plan))
 assert sum('file'in r for r in rows)==4
 with (D/'lock.json').open('x')as f:json.dump(dict(code=sha(Path(__file__)),parent=stages[-1][1],seed=0,wheel=sha(wheel),field=sha(F/'lock.json'),plan=sha(C/'plan.json'),registration=sha(D.parent/'selection/lock.json'),policy=sha(D.parent/'package/fallback/verified.json'),rows=rows),f,allow_nan=False,indent=1)
 print(sha(D/'lock.json'),sum('file'in r for r in rows))
