"""Reconsider cuboid orientations from input mask support and its camera pointmap.
Use six distinct assignments of axes. Only update supported poses with a
lower held-out cost. No mesh/scale change. No extra object input or annotations.
"""
from pathlib import Path
import sys
T=Path(__file__).resolve().parent
sys.path.insert(0,str(T.parent/'center'))
from inputs import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from itertools import permutations,product
from cog4d.grounding.footprint import _orient
prior=read(check(D/'pred.json','4f1feb69480f45ac93c228c3168ffad23acc1d3e2771f061806102ab70552807'))
A=B/'goal08_20261215/geometry/samples'
samples=read(check(A/'inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d'))
corners=np.array(list(product([-.5,.5],repeat=3)))
ang=np.arange(48)*np.pi/24
axes=np.array([np.cos(ang),np.sin(ang)])
def rim(x):return ((x[:,:2]/x[:,2:])@axes).max(0)
def candidate(x,ray,W0,y0,d,cloud,tree,i):
 extent=max(d); noise=.025*extent
 observed=rim(ray)
 rng=np.random.default_rng(i)
 tmp=x[rng.permutation(len(x))]
 train=tmp[:192];held=tmp[192:704]
 h=observed
 if np.min(h[:24]+h[24:])<=0:return
 o=np.r_[axes@h/24,1.]
 hull=corners*d
 def distances(x,W,y):
  diff=np.abs((x-y)@W)-.5*d
  return np.linalg.norm(np.maximum(diff,0.),axis=1)+np.minimum(diff.max(1),0.)
 def quality(W,y):
  if y[2]<=extent*.5:return np.inf
  edge=abs(rim(cloud[:4096]@W.T+y)-h)*y[2]
  dst=tree.query((held-y)@W)[0]
  return np.mean(np.minimum(dst,.10*extent))+.6*np.mean(np.minimum(edge,.12*extent))
 base=quality(W0,y0)
 if base<.025*extent:return
 def residual(W,y):
  p=hull@W.T+y
  edge=(rim(p)-h)*y[2]
  return np.r_[edge,distances(train,W,y)*.6]/noise
 def cost(v):return np.mean(np.log1p(v*v))
 seeds=[(cost(residual(W0,y0)),W0,y0)]
 for order in permutations(range(3)):
  W=W0[:,order].copy()
  W[:,np.argmin(d)]*=np.sign(np.linalg.det(W))
  y=o*(np.quantile(train[:,2],.10)+.5*(abs(W[2])@d))
  for _ in range(2):
   y[:2]+=(axes@(h-rim(hull@W.T+y))/24)*y[2]
  seeds.append((cost(residual(W,y)),W,y))
 best=(base,None,None)
 for j in np.argsort([r[0]for r in seeds])[:2]:
  _,W,y=seeds[j]
  def decode(t):return Rotation.from_rotvec(t[:3]).as_matrix()@W,y+t[3:]*extent
  def objective(t):return np.r_[residual(*decode(t)),t*2]
  res=least_squares(objective,np.zeros(6),loss='soft_l1',bounds=(-.5,.5),max_nfev=22)
  P,q=decode(res.x)
  val=quality(P,q)
  if val<best[0]:best=(val,P,q)
 if best[0]>.85*base or best[0]>.11*extent or best[1]is None:return
 return best[1],best[2],base/extent,best[0]/extent

def work(r):
 s,u=r['s'],r['u']; track=tracks[s,u]
 v,f,_=read_ascii_mesh_ply(check(meshes[s,u],r['mesh']))
 sc=track['scale']
 X=sample_mesh_surface(v,f,32768,stable_seed(0,u))*sc
 U,c,d=_orient(X)
 cloud=(X-c)@U
 err=np.abs(np.max(np.abs(cloud*2/d),axis=1)-1)
 a=dict(s=s,u=u,mesh=r['mesh'],label=r['label'],scale=sc,delta={},oldq={},newq={})
 if min(d[:2])/max(d[:2])<.55 or d[2]>.45*d[1]or np.median(err)>.22 or len(track['poses'])<24:return a
 cache=read(V/(s+'.json'))['tracks'][u]['cache'];a['cache']=cache
 h=next(q for q in samples['rows']if (s,u)==(q['s'],q['u']))
 a['masks']=h['sha256'];tree=cKDTree(cloud)
 with np.load(check(V/s/(u+'.npz'),cache))as z,np.load(check(A/h['file'],h['sha256']))as arr:
  for fid,q in sorted(r['poses']['irls'].items()):
   key=str(int(fid))
   if 'x'+key not in z or 'u'+key not in arr:continue
   W=z['T'+key]
   x=z['x'+key].astype(float)*track['depth_ratio'];uv=arr['u'+key]
   if len(x)<512 or len(uv)<24:continue
   ray=np.column_stack(((uv+.5)/[1920,1080],np.ones(len(uv))))@arr['K']
   R=W[:3,:3].T@np.array(q['rotation']); b=(np.array(q['translation'])-W[:3,3])@W[:3,:3]
   got=candidate(x,ray,R@U,R@c+b,d,cloud,tree,int(fid))
   if got is None:continue
   P,y,old,new=got
   rot=Rotation.from_matrix(W[:3,:3]@P@U.T).as_matrix()
   trans=W[:3,:3]@y+W[:3,3]-rot@c
   a['delta'][fid]=dict(scale=sc,rotation=rot.tolist(),translation=trans.tolist())
   a['oldq'][fid]=old;a['newq'][fid]=new
 print(s,r['label'],len(a['delta']),flush=True)
 return a
if __name__=='__main__':
 with ProcessPoolExecutor(10)as pool:rows=list(pool.map(work,prior['rows']))
 with (T/'lock.json').open('x')as f:json.dump(dict(code=sha(Path(__file__)),poses=sha(D/'pred.json'),rows=rows),f,allow_nan=False)
