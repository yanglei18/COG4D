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
def work(x):
 s,u=x['scene'],x['uid']
 t=tracks[s,u];scale=t['scale'];anchor=meshes[s,u]
 row=dict(s=s,u=u,old=sha(anchor),scale=scale,alternatives={})
 cache=read(V/(s+'.json'))['tracks'][u]['cache'];row['cache']=cache
 poses={};val={};training=[]
 with np.load(check(V/s/(u+'.npz'),cache)) as z:
  for i in sorted(map(int,t['poses'])):
   if 'x'+str(i)not in z or i in (x['baseline'],x['proposal']):continue
   q=t['poses'][str(i)]
   R=np.array(q['rotation']);b=np.array(q['translation'])
   T=z['T'+str(i)]
   xyz=z['x'+str(i)].astype(float)*t['depth_ratio']
   if i//10%3==1:
    poses[i]=PoseState(R,b)
    val[i]=VisibleFrame(xyz,T,(),0)
   else:
    # Use a contiguous reindex for the inner refinement split.
    A=T[:3,:3]
    training.append((len(training),xyz,A.T@R,(b-T[:3,3])@A))
 row['validation']=sorted(val)
 def sample(v,f):return sample_mesh_surface(v,f,32768,stable_seed(0,u+':candidate'))
 v,f,_=read_ascii_mesh_ply(anchor)
 base=sample(v,f)
 shapes={'anchor':base*scale};store={}
 batch=C/('batch'+str(x['slot']))
 for j,spec in enumerate(x['jobs']):
  idx=j+sum(len(q['jobs'])for q in plan[:x['index']]if q['slot']==x['slot'])
  rec=read(batch/('%02d.json'%idx))
  assert rec['plan_sha']==sha(C/'plan.json') and rec['track_uid']==u and rec['scene']==s and rec['random_seed']==spec['seed'] and rec['idx']==spec['idx']
  name=('base' if rec['idx']==x['baseline'] else 'alternate')+str(spec['seed'])
  v,f,col=read_ascii_mesh_ply(check(batch/rec['mesh'],rec['sha256']))
  X=sample(v,f)
  alignment=align_completions(X,base)
  r=dict(sha=rec['sha256'],error=alignment.error,scale=alignment.scale,R=alignment.pose.rotation.tolist(),b=alignment.pose.translation.tolist())
  row['alternatives'][name]=r
  if alignment.error>.18:continue
  v=alignment.apply(v);Y=alignment.apply(X)
  fit=refine_surface(v,Y,scale,training)
  if fit is not None and fit.vertices is not None:
   v=fit.vertices;r.update(gain=fit.held_gain,wins=fit.held_wins)
  shapes[name]=sample(v,f)*scale
  store[name]=v,f,col
 choice=select_projected_shape(shapes,poses,val,anchor='anchor')
 row['choice']=asdict(choice)
 if choice.selected!='anchor':
  file=D/(s+'_'+u+'.ply')
  write_mesh_ply(file,*store[choice.selected])
  row.update(file=file.name,sha256=sha(file))
 print(s,u[:9],choice.selected,choice.frame_count,choice.wins,flush=True)
 return row
if __name__=='__main__':
 assert not (D/'lock.json').exists()
 with ProcessPoolExecutor(10) as pool:rows=list(pool.map(work,plan))
 with (D/'lock.json').open('x')as f:json.dump(dict(code=sha(Path(__file__)),parent=stages[-1][1],seed=0,wheel=sha(wheel),plan=sha(C/'plan.json'),rows=rows),f,allow_nan=False,indent=1)
 print(sha(D/'lock.json'),sum('file'in r for r in rows))
