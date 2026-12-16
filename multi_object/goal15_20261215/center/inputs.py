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
wheel=check(next((B/'goal14_20261215/package/release').glob('*.whl')),'14146d413f4f6adc306220ca8f8ef8c4c44f7001ebe659d14acd18459182e2bf')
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
stages.append(('goal14_20261215/transfer_full','47de3fde4f0a83db32987e46867db3bf6a64e36bc7bd2047fae1eeec936aa021'))
for folder,h in stages:
 a=read(check(B/folder/'lock.json',h))
 for r in a.get('rows',a.get('overrides')):
  k=r['s'],r['u']
  assert sha(meshes[k])==r.get('mesh',r.get('old')) and (folder==stages[1][0] or tracks[k]['scale']==r['scale'])
  if 'file'in r:meshes[k]=check(B/folder/r['file'],r['sha256'])
