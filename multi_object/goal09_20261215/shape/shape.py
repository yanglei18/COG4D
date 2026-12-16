"""Prediction-only geometry from G08. Never import the scoring program."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
G8=ROOT.parents[1]/'goal08_20261215'
GEO=G8/'geometry'
sys.path.insert(0,str(GEO))
from source8 import (read,sha,checked,scenes,source,output,observations,
                     sample_mesh_surface,stable_seed,read_ascii_mesh_ply,write_mesh_ply)
LOCK=GEO/'balanced/lock.json'
manifest=read(G8/'package/balanced/bundle.json')
assert manifest['lock']==sha(LOCK)
for r in read(LOCK)['rows']:
    s,u=r['s'],r['u']
    t=scenes[s][u]
    assert sha(source[s,u])==r['mesh']
    if 'file' in r:source[s,u]=checked(LOCK.parent/r['file'],r['sha256'])
    t['mesh_sha256']=sha(source[s,u])
    assert t['mesh_sha256']==manifest['files'][t['mesh']]
    t['scale']=r['scale']
    if 'posefile' in r:t['poses']=read(checked(LOCK.parent/r['posefile'],r['posehash']))

def rounded(d,r,omit):
    # Shared edge vertices. Project a six-face grid onto the rounded surface.
    def coords(h):
        return np.unique(np.r_[np.linspace(-h,h,25),np.linspace(-h,-h+r,5),np.linspace(h-r,h,5)])
    grid=[coords(h) for h in d/2]
    verts={}; faces=[]
    for k in range(3):
        a,b=(k+1)%3,(k+2)%3
        for sign in [-1,1]:
            indices=np.empty((len(grid[a]),len(grid[b])),int)
            for i,x in enumerate(grid[a]):
                for j,y in enumerate(grid[b]):
                    v=np.zeros(3)
                    v[k]=sign*d[k]/2;v[a]=x;v[b]=y
                    indices[i,j]=verts.setdefault(tuple(v),len(verts))
                    if i*j==0:continue
                    if k==2 and sign==omit and max(abs(grid[a][i-1]),abs(x))<=d[a]/2-r and max(abs(grid[b][j-1]),abs(y))<=d[b]/2-r:continue
                    l,m,n,o=indices[i-1:i+1,j-1:j+1].ravel()
                    faces.extend([[l,n,o][::sign],[l,o,m][::sign]])
    v=np.array(list(verts)); core=np.clip(v,-d/2+r,d/2-r)
    v=core+(v-core)*(r/np.linalg.norm(v-core,axis=1))[:,None]
    ids,idx=np.unique(np.asarray(faces).ravel(),return_inverse=True)
    return v[ids],idx.reshape(-1,3)

def generate():
    from footprint import orient,planes
    methods=['closed','support']
    records={m:[] for m in methods}
    for m in methods:(ROOT/m).mkdir()
    for (s,u),file in source.items():
        t=scenes[s][u]; scale=t['scale']
        row=dict(s=s,u=u,label=t['label'],mesh=t['mesh_sha256'],scale=scale)
        for m in methods:records[m].append(row.copy())
        v,f,col=read_ascii_mesh_ply(file)
        X=sample_mesh_surface(v,f,32768,stable_seed(0,u))*scale
        P,c,d=orient(X)
        flat=d[2]/min(d[:2])
        err=np.median(abs(.5-np.max(abs((X-c)@P/d),axis=1)))
        if flat>.45 or min(d[:2])/max(d[:2])<.55 or err>.11:continue
        normal=np.asarray(planes[s]['n'])
        obs=[(normal@R@P[:,2],normal@(R@c+b)) for i,x,R,b in observations(s,u,t)]
        cos,heights=np.array(obs).T
        stability=np.quantile(abs(heights-np.median(heights)),.75)/max(d)
        sign=int(np.sign(np.median(cos))) if len(obs)>=20 and abs(np.median(cos))>.93 and stability<.10 else 0
        print(s,t['label'],d,np.median(cos),stability,sign,flush=True)
        radius=min(.12*d[2],.04*min(d[:2]))
        for m in methods:
            omit=sign if m=='support' else 0
            a,b=rounded(d,radius,omit)
            a=(a@P.T+c)/scale
            p=ROOT/m/(s+'_'+u+'.ply')
            write_mesh_ply(p,a,b,col[cKDTree(v).query(a)[1]])
            records[m][-1].update(file=p.name,sha256=sha(p),basis=P.tolist(),center=c.tolist(),size=d.tolist(),radius=float(radius),omit=omit)
    for m in methods:
        output(ROOT/m/'lock.json',dict(method=m,parent=sha(LOCK),source=sha(Path(__file__)),script=sha(Path(__file__)),seed=0,rows=records[m],inputs=sha(GEO/'samples/inputs.json'),orient=sha(GEO/'footprint.py')))

if __name__=='__main__':generate()
