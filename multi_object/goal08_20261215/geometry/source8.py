"""Prediction-only access to the frozen G07 mesh, poses and single-camera cache."""
import numpy as np, sys, json
from pathlib import Path
D=Path(__file__).resolve().parent; B=D.parents[1]; G7=B/'goal07_20261215'
sys.path.insert(0,str(G7/'geometry'))
import source as old
from source import read,checked,sha,output,stable_seed,sample_mesh_surface,read_ascii_mesh_ply,write_mesh_ply,observations,basis,span,scenes,keys,camera_pose
C=G7/'geometry/combined'; manifest=read(C/'lock.json')
assert manifest['bundle']==sha(old.M/'bundle.json') and manifest['script']==sha(G7/'geometry/combine.py')
source={}
for r in manifest['rows']:
    s,u=r['s'],r['u'];t=scenes[s][u]
    assert r['mesh']==t['mesh_sha256']
    file=checked(C/r['file'],r['sha256']) if 'file'in r else old.source(s,u,t)
    t['mesh_sha256']=sha(file)
    source[s,u]=file
    if 'posefile'in r:t['poses']=read(checked(C/r['posefile'],r['posehash']))
assert len(keys)==len(source)==16 and sum(len(scenes[s][u]['poses'])for s,u in keys)==1942
def cloud(s,u,n=32768):
    v,f,_=read_ascii_mesh_ply(source[s,u])
    return sample_mesh_surface(v,f,n,stable_seed(0,u))*scenes[s][u]['scale']
def lock(name,rows,script,**kw):
    assert len(rows)==len(keys)
    output(D/name/'lock.json',dict(method=name,parent=sha(C/'lock.json'),source=sha(D/'source8.py'),script=sha(Path(script)),seed=0,rows=rows,**kw))
def record(s,u):
    t=scenes[s][u]
    return dict(s=s,u=u,label=t['label'],mesh=t['mesh_sha256'],scale=t['scale'])
