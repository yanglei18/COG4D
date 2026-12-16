"""Handle near-symmetry with a shortest path on rotations that preserve the source surface.
Select signs without changing the box center, and verify a separate center refit.
"""
from pathlib import Path
import sys
T=Path(__file__).resolve().parent
sys.path.insert(0,str(T.parent/'center'))
wheel15=next((T.parent/'package/final').glob('*.whl'))
import hashlib
assert hashlib.sha256(wheel15.read_bytes()).hexdigest()=='bb0fb6d38d114e25edbfe0e9f06f0d242159784f7c4347a366239d3167b7f907'
sys.path.insert(0,str(wheel15))
from cog4d.grounding.mixed_refinement import MixedRefinement,refine_centroids
from inputs import *
from scipy.spatial import cKDTree
from cog4d.grounding.mixed_refinement import MixedRefinement,refine_centroids
from cog4d.grounding.footprint import _orient
source=read(check(D/'pred.json','4f1feb69480f45ac93c228c3168ffad23acc1d3e2771f061806102ab70552807'))
changes=read(check(T.parent/'axes/lock.json','70a492cacfabdf16e39e045efe0dc40457fa3e6311942ecdfaf52c4c0c830378'))
def align(x,states):
 U,c,d=_orient(x)
 cloud=(x-c)@U
 tree=cKDTree(cloud)
 transforms=[np.eye(3)]
 errors=[]
 for axis in range(3):
  sign=-np.ones(3);sign[axis]=1.
  # Only a near-symmetry of the actual sampled shape may be used.
  gap=tree.query(cloud[:8192]*sign)[0]/max(d)
  errors.append(np.quantile(gap,[.5,.95]).tolist())
  if np.median(gap)<.015 and np.quantile(gap,.95)<.04:
   transforms.append(U@np.diag(sign)@U.T)
 n=len(states);m=len(transforms)
 if m==1:return states,errors,[0]*n
 ids=sorted(states)
 R=np.stack([states[i].rotation for i in ids])
 A=R[:,None]@np.stack(transforms)[None]
 # Cost relative to retaining the original sign. Neighbor separation uses elapsed time.
 def angle(dots):return np.arccos(np.clip((dots-1)/2,-1,1))
 trans=angle(np.einsum('ntab,nsab->nts',A[:-1],A[1:]))
 trans=np.minimum(trans,np.pi/2)/np.maximum(1,np.diff(ids)[:,None,None])
 penalty=np.ones(m)*np.deg2rad(1.0);penalty[0]=0
 prev=penalty;links=[]
 for step in trans:
  cost=prev[:,None]+step
  links.append(cost.argmin(axis=0));prev=cost.min(axis=0)+penalty
 path=[int(prev.argmin())]
 for prev in links[::-1]:path.append(int(prev[path[-1]]))
 path.reverse()
 new=dict(states)
 for i,k in zip(ids,path):
  if k:
   pose=states[i];r=pose.rotation@transforms[k]
   new[i]=PoseState(r,pose.translation+(pose.rotation-r)@c)
 return new,errors,path
def work(pair):
 r,t=pair;s,u=r['s'],r['u'];sc=t['scale']
 assert t['s']==s and t['u']==u
 ret=dict(s=s,u=u,label=r['label'],mesh=r['mesh'],stable={},joint={})
 if not t['delta']:return ret
 pm=r['poses']['irls']|t['delta']
 states={int(i):PoseState(np.array(q['rotation']),np.array(q['translation']))for i,q in pm.items()}
 v,f,_=read_ascii_mesh_ply(check(meshes[s,u],r['mesh']))
 sample=sample_mesh_surface(v,f,32768,stable_seed(0,u))
 new,err,path=align(sample*sc,states)
 ret['symmetry']=err;ret['path']=path
 fit=MixedRefinement(sc,new,tuple(sorted(states)))
 updated,it=refine_centroids(sample[:8192],fit,{i:float(i) for i in states})
 for key,values in [('stable',new),('joint',updated.poses)]:
  for i,q in values.items():
   if q is not states[i]:
    ret[key][f'{i:05d}']=dict(scale=sc,rotation=q.rotation.tolist(),translation=q.translation.tolist())
 print(s,r['label'],np.round(err,3).tolist(),len(ret['stable']),len(ret['joint']),flush=True)
 return ret
if __name__=='__main__':
 with ProcessPoolExecutor(6)as pool:rows=list(pool.map(work,zip(source['rows'],changes['rows'],strict=True)))
 with (T/'lock.json').open('x')as f:json.dump(dict(code=sha(Path(__file__)),axes=sha(T.parent/'axes/lock.json'),poses=sha(D/'pred.json'),rows=rows),f,allow_nan=False)
