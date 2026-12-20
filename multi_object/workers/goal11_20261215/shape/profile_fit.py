"""cam1 only. Infer distal handle corrections from disconnected contour profiles."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent
G=D.parents[1]/'goal10_20261215'
sys.path.insert(0,str(G/'fusion'))
import field as F
import footprint as fp
import vessel
lock=F.ROOT/'field/lock.json'

def project(q):
    return q[:,:2]/q[:,2:]

def setup():
    bundle,T=F.inputs()
    rows=F.read(lock)['rows']
    data=[]
    for r in rows:
        key=r['s'],r['u']
        t=T[key]
        assert t['mesh_sha256']==r['mesh'] and t['scale']==r['scale']
        file=F.checked(lock.parent/r['file'],r['sha256']) if 'file' in r else F.source[key]
        v,f,col=F.read_ascii_mesh_ply(file)
        X=F.sample_mesh_surface(v,f,65536,F.stable_seed(0,r['u']))*r['scale']
        frame=vessel.shape(X)
        if frame is None:continue
        U,c,d=frame
        R=np.mean(d[:2])/2
        z=(X-c)@U/R
        print(r['s'],t['label'],'diameters',d/R)
        cache=fp.load(key)
        frames=[]
        for i,x,A,b in F.observations(*key,t):
            if 'u'+str(i) not in cache:continue
            W=A@U
            center=(A@c+b)/R
            mask=fp.samples(cache,i)
            frames.append((i,W,center,mask))
        data.append((key,v,f,col,U,c,R,z,frames))
    return rows,data

def profiles(z,frames):
    # Body center and projected radius establish local image units.
    tail=z[z[:,0]<-1.25]
    base=np.median(tail[:,1:],axis=0)
    tip=np.quantile(-tail[:,0],.995)
    print('tail',base,tip)
    rows=[]
    for i,W,C,m in frames:
        mid=project(C[None,:])[0]
        end=project(C[None,:]+np.r_[-tip,base]@W.T)[0]
        dx=end-mid
        length=np.linalg.norm(dx)
        if length*C[2]<tip*.75:continue
        E=np.column_stack([dx,[-dx[1],dx[0]]])/length
        def loc(a):return (project(a)-mid)@E*C[2]
        pred=loc(tail@W.T+C)
        obs=loc(m)
        obs=obs[np.abs(obs[:,1])<.8]
        if len(obs)<32:continue
        a,b=np.quantile(pred[:,0],.997),np.quantile(obs[:,0],.997)
        if not .8<b/a<1.2:continue
        def profile(y,h):
            out=[]
            for step in [.1,.2,.3,.4]:
                yr=y[np.abs(y[:,0]-h+step)<.045,1]
                if len(yr)<5:continue
                lo,hi=np.quantile(yr,[.02,.98])
                if hi-lo<.05:continue
                out.append([(lo+hi)*.5,hi-lo])
            return np.median(out,axis=0) if len(out)>=2 else None
        p=profile(pred,a);q=profile(obs,b)
        if p is None or q is None:continue
        rows.append((i,b-a,q[0]-p[0],q[1]/p[1],p[1],q[1],W,C,E))
    return base,tip,rows

if __name__=='__main__':
    rows,data=setup()
    for item in data:
        base,tip,p=profiles(*item[-2:])
        vals=np.array([r[:6] for r in p])
        print(len(vals),np.quantile(vals,[.1,.25,.5,.75,.9],axis=0).round(3))
        print(vals[::10].round(3))
