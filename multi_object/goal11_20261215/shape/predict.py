"""Estimate a shared handle bend and cross-section from the cam1 silhouette."""
from profile_fit import D,F,fp,lock,setup,profiles,np,least_squares,Path
import profile_fit,vessel
methods=['section','bend','joint']

def fit(base,tip,records,z):
    # Estimate y,z scales via the support of each projected section,
    # centering independently so a pose shift does not inflate thickness.
    tail=z[(z[:,0]<-tip+.45)&(z[:,0]>-tip+.07)]
    half=np.diff(np.quantile(tail[:,1:],[.01,.99],axis=0),axis=0)[0]/2
    matrices=[]
    for i,dl,dy,ratio,p,q,W,C,E in records:
        x=C+W@np.r_[-tip+.25,base]
        J=E.T@np.column_stack([np.eye(2),-x[:2]/x[2]])@W*C[2]/x[2]
        matrices.append(J)
    J=np.asarray(matrices)
    train=np.asarray([(r[0]//10)%3!=1 for r in records])
    y=np.array([[dl,dy,p,q] for i,dl,dy,ratio,p,q,*_ in records])
    assert min(train.sum(),(~train).sum())>=10
    def width(k):
        a=(J[:,1,1:]*half)**2
        return y[:,2]*np.sqrt((a@(k*k))/a.sum(1))
    def residual(k):
        return np.r_[(width(k)-y[:,3])[train]/.018,(k-1)/.12]
    k=least_squares(residual,[1.,1.],bounds=(.45,1.5),loss='soft_l1').x
    def error(d):
        return J@d-y[:,:2]
    def cost(d):
        return np.r_[(error(d)[train]/[.05,.03]).ravel(),d/.08]
    delta=least_squares(cost,np.zeros(3),bounds=(-.2,.2),loss='soft_l1').x
    h=np.column_stack([np.abs(y[:,2]-y[:,3]),np.abs(width(k)-y[:,3]),
                       np.linalg.norm(y[:,:2],axis=1),np.linalg.norm(error(delta),axis=1)])
    print('section scales',k,'shift',delta,'held median',np.median(h[~train],axis=0),flush=True)
    return k,delta,dict(frames=[r[0] for r in records],measurements=y.tolist(),train=train.tolist(),
                   residuals=h.tolist(),half=half.tolist(),k=k.tolist(),delta=delta.tolist(),tip=tip,base=base.tolist())

def warp(z,k,d,base,tip):
    a=z.copy()
    t=np.clip((-z[:,0]-1.04)/.61,0,1)[:,None]
    t=t*t*(3-2*t)
    a[:,1:]+=t*(z[:,1:]-base)*(k-1)
    a+=t*np.maximum(-z[:,:1]-1.04,0)*d/(tip-.25-1.04)
    return a

def check(v,f,a):
    def normals(v):
        p,q,r=v[f].astype(float).transpose(1,0,2)
        return np.cross(q-p,r-p)
    n,m=normals(v),normals(a)
    ok=np.linalg.norm(n,axis=1)>1e-13
    ratios=np.sum(m[ok]*n[ok],axis=1)/np.sum(n[ok]**2,axis=1)
    assert np.min(ratios)>0
    return float(np.min(ratios))

def main():
    rows,data=setup()
    assert len(rows)==16
    out={m:[] for m in methods}
    for m in methods:(D/m).mkdir()
    for key,v,f,col,U,c,R,z,frames in data:
        base,tip,p=profiles(z,frames)
        if len(p)<40:continue
        k,delta,stats=fit(base,tip,p,z)
        s,u=key
        r=next(r for r in rows if (r['s'],r['u'])==key)
        xyz=(v.astype(float)*r['scale']-c)@U/R
        for m in methods:
            q=warp(xyz,k if m!='bend' else np.ones(2),delta if m!='section' else np.zeros(3),base,tip)
            a=v.astype(float)+(q-xyz)@U.T*R/r['scale']
            path=D/m/r['file']
            F.write_mesh_ply(path,a,f,col)
            v2,f2,c2=F.read_ascii_mesh_ply(path)
            assert np.array_equal(f2,f) and np.array_equal(c2,col) and np.isfinite(v2).all()
            assert np.array_equal(v2[xyz[:,0]>=-1.04],v[xyz[:,0]>=-1.04])
            ratio=check(v,f,v2)
            out[m].append(dict(s=s,u=u,file=path.name,sha256=F.sha(path),old=r['sha256'],
                vertices=len(v),faces=len(f),changed=int((v2!=v).any(1).sum()),normal_ratio=ratio,
                R=float(R),center=c.tolist(),U=U.tolist(),stats=stats))
    for m in methods:
        assert out[m]
        F.output(D/m/'lock.json',dict(parent=F.sha(lock),method=m,primary='joint',seed=0,
            inputs=F.sha(fp.Q/'inputs.json'),scripts={p.name:F.sha(p) for p in map(Path,
            [__file__,profile_fit.__file__,fp.__file__,vessel.__file__,F.__file__])},overrides=out[m]))
    F.output(D/'locked.json',{m:F.sha(D/m/'lock.json') for m in methods})

if __name__=='__main__':main()
