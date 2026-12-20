"""Recover the frozen G42 local frame from the same G37 source, on the local workstation."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
T=H.parents[1]
sys.path[:0]=[str(T.parent/'COG4D/src'),str(T/'cog4d_goal41_20261216/pan')]
from pan import a,rad,lock,file,hashlib,np,json
p=T/'cog4d_goal42_20261216/vessel/manifest.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='dca1bc4bed70a6efd69532bcffd6380e747a555caa4a1401e1f1a738fc9005be'
z=json.loads(p.read_bytes())
assert hashlib.sha256(file.read_bytes()).hexdigest()==z['inputs_sha256'][str(file.relative_to(T))]
ori=np.array([.04813753,.00041143,a.height/(2*rad)-.02309202])
c=a.center+ori@a.axes.T*rad
with (H/'frame.json').open('x') as f:
    json.dump(dict(mesh=z['sha256'],basis=a.axes.tolist(),center=c.tolist(),radius=rad*.9837728344797849),f)
