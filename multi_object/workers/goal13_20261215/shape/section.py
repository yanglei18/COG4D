"""Estimate face cross sections from cam1 RGB depth, preserving the complete mesh."""
import sys,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parents[1]; G=B/'goal10_20261215/fusion'
sys.path.insert(0,str(G))
import field as F
import footprint as fp
H=B/'goal12_20261215/body/joint'
meshes=F.source.copy()
for p in (G/'field',H):
    m=F.read(p/'lock.json')
    for r in m.get('rows',m.get('overrides')):
        if 'file' in r:meshes[r['s'],r['u']]=F.checked(p/r['file'],r['sha256'])

from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
modes=('section','span')
def check(v,f,a):
    def normals(v):
        p,q,r=v[f].astype(float).transpose(1,0,2)
        return np.cross(q-p,r-p)
    n,m=normals(v),normals(a)
    ok=np.linalg.norm(n,axis=1)>1e-13
    ratios=np.sum(m[ok]*n[ok],axis=1)/np.sum(n[ok]**2,axis=1)
    return float(np.min(ratios))

def basis(y,k):
    b=np.delete(y,k,axis=1)
    return np.column_stack([np.ones(len(y)),b**2,b**6])

def fit(item):
    (s,u),t=item
    v,f,col=F.read_ascii_mesh_ply(meshes[s,u])
    X=F.sample_mesh_surface(v,f,65536,F.stable_seed(0,u))*t['scale']
    P,c,d=fp.orient(X)
    Y=(X-c)@P*2/d
    err=abs(abs(Y).max(1)-1)
    stats=dict(s=s,u=u,d=d.tolist(),med=float(np.median(err)),q90=float(np.quantile(err,.9)),frames=len(t['poses']),old=F.sha(meshes[s,u]))
    if d[2]>.45*d[1] or min(d[:2])<.55*max(d[:2]) or stats['med']>.075 or stats['q90']>.20 or stats['frames']<24:return stats,{}
    # Predict a normal offset on each pair of opposite faces in local coordinates.
    tree=cKDTree(Y*d)
    data=[[] for _ in range(3)]
    for i,x,A,b in F.observations(s,u,t):
        y=((x[::3]-b)@A-c)@P*2/d
        C=(-b@A-c)@P
        view=C/np.linalg.norm(C)
        dist,index=tree.query(y*d)
        hit=Y[index]
        for k in range(3):
            if abs(view[k])<.25:continue
            use=(dist<.16*d.max())&(hit[:,k]*np.sign(view[k])>.75)&(np.max(abs(np.delete(hit,k,axis=1)),axis=1)<.94)
            if use.sum()<30:continue
            z=hit[use]
            diff=(y[use,k]-z[:,k])*np.sign(view[k])
            data[k].append((i,basis(z,k),diff))
    coeff=[];stats['fits']=[]
    for k,frames in enumerate(data):
        train=[r for r in frames if r[0]//10%3!=1]
        held=[r for r in frames if r[0]//10%3==1]
        stats['fits'].append(dict(train=len(train),held=len(held)))
        if len(train)<10 or len(held)<6:
            coeff.append(np.zeros(5));continue
        # Equal support per frame, robust regression with a shrinkage prior.
        n=96
        J=[];b=[]
        for i,M,z in train:
            ids=np.linspace(0,len(z)-1,n,dtype=int)
            J.extend(M[ids]);b.extend(z[ids])
        J=np.array(J);b=np.array(b)
        sigma=.025*d.max()/d[k]
        prior=np.array([.04,.08,.08,.10,.10])
        def objective(q):
            return np.r_[(J@q-b)/sigma,np.tile(q/prior,n)]
        q=least_squares(objective,np.zeros(5),loss='soft_l1',bounds=(-.12,.12)).x
        q*=min(1.,.20/max(np.sum(abs(q)),1e-9))
        coeff.append(q)
        quality=[[i,np.median(abs(z)),np.median(abs(z-M@q)),np.median(abs(z-q[0]))] for i,M,z in held]
        stats['fits'][-1].update(q=q.tolist(),held_errors=quality)
    V=(v.astype(float)*t['scale']-c)@P*2/d
    stats.update(P=P.tolist(),c=c.tolist())
    out={}
    for mode in modes:
        W=V.copy()
        for k,q in enumerate(coeff):
            W[:,k]*=1+(basis(V,k)@q if mode=='section' else q[0])
        p=v.astype(float)+((W-V)*d/2)@P.T/t['scale']
        path=D/mode/(s+'_'+u+'.ply')
        F.write_mesh_ply(path,p,f,col)
        v2,f2,c2=F.read_ascii_mesh_ply(path)
        assert np.array_equal(f,f2) and np.array_equal(c2,col) and np.isfinite(v2).all()
        ratio=check(v,f,v2)
        assert ratio>0
        out[mode]=dict(s=s,u=u,file=path.name,sha256=F.sha(path),old=stats['old'],vertices=len(v),faces=len(f),min_dot_ratio=ratio,scale=t['scale'])
    return stats,out

if __name__=='__main__':
    tracks=F.inputs()[1]
    for mode in modes:(D/mode).mkdir()
    with ProcessPoolExecutor(6) as pool:results=list(pool.map(fit,tracks.items()))
    locks={}
    for mode in modes:
        path=D/mode/'lock.json'
        F.output(path,dict(method=mode,parent=F.sha(H/'lock.json'),script=F.sha(Path(__file__)),primary='section',seed=0,stats=[s for s,r in results],overrides=[r[mode] for s,r in results if r]))
        locks[mode]=F.sha(path)
    F.output(D/'locked.json',locks)
    for row,over in results:
        if over:print(row['s'],row['u'],[np.round(v.get('q',[]),4).tolist() for v in row['fits']])
