"""Read only prediction caches. Resolve relative motion of near-spheres and round vessels."""
from pathlib import Path
import sys
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'shape'))
from shape import *
from vessel import shape as detect
from planefit import load,samples
def classify(s,u):
    t=scenes[s][u]
    v,f,col=read_ascii_mesh_ply(source[s,u])
    x=sample_mesh_surface(v,f,32768,stable_seed(0,u))*t['scale']
    center=np.linalg.lstsq(np.c_[2*x,np.ones(len(x))],(x*x).sum(1),rcond=None)[0][:3]
    d=np.linalg.norm(x-center,axis=1)
    if d.std()/d.mean()<.05:return 'sphere',center,d.mean()
    m=detect(x)
    if m:return ('bowl',*m)
def pairs():
    for s,tracks in scenes.items():
        if len(tracks)<2:continue
        found={u:c for u in tracks if (c:=classify(s,u))}
        for v,b in found.items():
            if b[0]!='bowl':continue
            for u,k in found.items():
                if k[0]!='sphere':continue
                yield s,v,u,b[1:],k[1:]
def relative(s,v,u,b,k):
    U,c,d=b; o,r=k
    for i,pts,R,t in observations(s,v,scenes[s][v]):
        q=scenes[s][u]['poses'].get(str(i))
        if q is None:continue
        P=scenes[s][v]['poses'][str(i)]
        ball=np.asarray(q['rotation'])@o+q['translation']
        pose=np.asarray(P['rotation'])
        delta=(ball-P['translation'])@pose-c
        W=R@U
        a=R@c+t
        offset=delta@U
        center=a+W@offset
        yield i,pts,R,t,W,a,center,offset
if __name__=='__main__':
    for s,v,u,b,k in pairs():
        U,c,d=b;o,r=k
        print(s,'size',d,r)
        for i,pts,R,t,W,y,center,offset in relative(s,v,u,b,k):
            if i%10:continue
            print(i,'n',W[:,2].round(2),'dz',round(center[2]-y[2],3),'offset',offset.round(3),'gap',round(offset[2]+.5*d[2]-r,3),'excess',round(np.linalg.norm(offset[:2])+r-.5*d[1],3))
