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
def work(x):
 s,u=x['scene'],x['uid'];t=tracks[s,u];scale=t['scale'];anchor=meshes[s,u]
 row=dict(s=s,u=u,old=sha(anchor),scale=scale,kind=rule[s,u])
 if rule[s,u]=='baseline':return row
 rec=next(r for r in prev['rows'] if (r['s'],r['u'])==(s,u))
 assert rec['old']==row['old'] and rec['scale']==scale
 q=rec['alternatives']['alternate0']
 assert q['error']<=.18
 j=next(j for j,spec in enumerate(x['jobs']) if spec['idx']==x['proposal'] and spec['seed']==0)
 idx=j+sum(len(v['jobs'])for v in plan[:x['index']]if v['slot']==x['slot'])
 folder=C/('batch'+str(x['slot']))
 job=read(folder/('%02d.json'%idx))
 assert job['plan_sha']==sha(C/'plan.json') and job['track_uid']==u and job['scene']==s and job['random_seed']==0 and job['idx']==x['proposal'] and job['sha256']==q['sha']
 v,f,col=read_ascii_mesh_ply(check(folder/job['mesh'],q['sha']))
 R=np.array(q['R']);b=np.array(q['b'])
 assert np.linalg.det(R)>0 and np.allclose(R.T@R,np.eye(3))
 v=q['scale']*(v@R.T)+b
 cache=read(V/(s+'.json'))['tracks'][u]['cache'];row['cache']=cache
 observations=[]
 with np.load(check(V/s/(u+'.npz'),cache)) as z:
  for i in sorted(map(int,t['poses'])):
   if 'x'+str(i)not in z:continue
   pose=t['poses'][str(i)]
   T=z['T'+str(i)];A=T[:3,:3]
   xyz=z['x'+str(i)].astype(float)*t['depth_ratio']
   observations.append((i,xyz,A.T@np.array(pose['rotation']),(np.array(pose['translation'])-T[:3,3])@A))
 samples=sample_mesh_surface(v,f,65536,stable_seed(0,u))
 fit=refine_surface(v,samples,scale,observations)
 if fit is not None:
  row['refine']=dict(accepted=fit.vertices is not None,wins=fit.held_wins,gain=fit.held_gain,frames=fit.frames,shift=fit.max_shift)
  if fit.vertices is not None:v=fit.vertices
  print(s,u,row['refine'],flush=True)
 file=D/(s+'_'+u+'.ply')
 write_mesh_ply(file,v,f,col)
 row.update(file=file.name,sha256=sha(file),transform=q,seed=0,frame=job['idx'])
 print(s,u,job['idx'],len(v),len(f),flush=True)
 return row
if __name__=='__main__':
 assert not (D/'lock.json').exists()
 with ProcessPoolExecutor(4) as pool:rows=list(pool.map(work,plan))
 assert sum('file'in r for r in rows)==4
 with (D/'lock.json').open('x')as f:json.dump(dict(code=sha(Path(__file__)),parent=stages[-1][1],seed=0,wheel=sha(wheel),plan=sha(C/'plan.json'),registration=sha(D.parent/'selection/lock.json'),policy=sha(D.parent/'package/fallback/verified.json'),rows=rows),f,allow_nan=False,indent=1)
 print(sha(D/'lock.json'),sum('file'in r for r in rows))
