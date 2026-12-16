"""Fit a persistent round vessel from the isolated cam1 body contour and flatten the bowed support plate."""
from pathlib import Path
import sys,json,numpy as np
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;H=D.parents[1]/'goal11_20261215/shape'
sys.path.insert(0,str(H))
from profile_fit import F,fp,vessel
from predict import check
from scipy.spatial import ConvexHull
modes=['contour','plate','joint']
def fit():
    source=H/'joint/lock.json'
    overrides=F.read(source)['overrides']
    assert len(overrides)==1
    e,=overrides
    s,u=e['s'],e['u']
    t=F.inputs()[1][s,u]
    v,f,col=F.read_ascii_mesh_ply(F.checked(H/'joint'/e['file'],e['sha256']))
    X=F.sample_mesh_surface(v,f,65536,F.stable_seed(0,u))*t['scale']
    U,c,d=vessel.shape(X);R=np.mean(d[:2])/2
    z=(X-c)@U/R
    assert np.max(abs(d[:2]/R-2))<.1
    span=np.linalg.norm(z[:,:2],axis=1)
    floor=z[span<.8];rho=np.linalg.norm(floor[:,:2],axis=1)
    # Fit the low-frequency radial deformation, leaving all thickness and both sides intact.
    bins=np.linspace(0,.8,9)
    mids=(bins[1:]+bins[:-1])/2
    height=np.array([np.median(floor[(rho>=l)&(rho<h),2]) for l,h in zip(bins,bins[1:])])
    assert np.max(abs(np.diff(height)))<.15
    target=np.median(floor[(rho>=.55)&(rho<.8),2])
    def flatten(points):
        r=np.linalg.norm(points[:,:2],axis=1)
        w=np.clip((.9-r)/.18,0,1)
        return w*w*(3-2*w)*(target-np.interp(r,mids,height))
    # Exclude the long extension using its measured principal direction.
    hull=z[(z[:,0]>-.98)&(span<1.06)]
    hull=hull[ConvexHull(hull).vertices]
    cache=fp.load((s,u))
    theta=2*np.pi*np.arange(64)/64
    axes=np.c_[np.cos(theta),np.sin(theta)]
    def uv(p):return p[:,:2]/p[:,2:]
    rows=[]
    for i,x,A,b in F.observations(s,u,t):
        if 'u'+str(i)not in cache:continue
        W=A@U;C=(A@c+b)/R;obs=uv(fp.samples(cache,i))
        # Only supporting lines facing away from the handle are reliable. Remove
        # translation by pairing opposing lines after clipping the handle.
        proj=uv(C+hull@W.T);mid=uv(C[None,:])[0]
        h=uv((C-W[:,0])[None,:])[0]-mid;h/=np.linalg.norm(h)
        tag=(obs-mid)@h*C[2]
        visible=obs[tag<1.04]
        if len(visible)<256:continue
        bound=np.max(visible@axes.T,axis=0)
        normal=np.c_[axes,-bound]
        mask=(np.abs(axes@h)<.78)&(np.abs((proj@axes.T).max(0)-bound)*C[2]<.25)
        if mask.sum()<16:continue
        L=normal[mask]@W
        hit=hull[np.argmax(hull@L.T,axis=0)]
        J=np.stack([np.sum(hit[:,:2]*L[:,:2],axis=1),hit[:,2]*L[:,2]],axis=1)
        base=np.sum(hit*L,axis=1)+normal[mask]@C
        M=np.eye(len(base))-axes[mask]@np.linalg.pinv(axes[mask])
        rows.append((i,J,base,M,h,C,W,bound,mask))
    A=np.concatenate([M@J for i,J,_,M,*_ in rows if (i//10)%3!=1])
    b=np.concatenate([M@base for i,J,base,M,*_ in rows if (i//10)%3!=1])
    delta=least_squares(lambda d:np.r_[(A@d+b)/.025,d/[.04,.12]],np.zeros(2),bounds=([-.12,-.35],[.12,.35]),loss='soft_l1').x
    train,held=[],[]
    for i,J,base,M,h,C,W,bound,mask in rows:
        def err(q):
            edges=np.max(uv(C+(hull*[1+q[0],1+q[0],1+q[1]])@W.T)@axes[mask].T,axis=0)
            return np.median(np.abs(M@(edges-bound[mask])))*C[2]
        (held if (i//10)%3==1 else train).append([int(i),err([0,0]),err(delta)])
    print('height',height,'target',target,'delta',delta,'train,held',np.median(train,0),np.median(held,0),flush=True)
    assert min(len(train),len(held))>=30
    xyz=(v.astype(float)*t['scale']-c)@U/R
    out={}
    for mode in modes:
        q=xyz.copy()
        if mode!='contour':q[:,2]+=flatten(q)
        if mode!='plate':
            w=np.clip((1.53+q[:,0])/.5,0,1)
            q+=w[:,None]*[delta[0],delta[0],delta[1]]*q
        p=v.astype(float)+(q-xyz)@U.T*R/t['scale']
        folder=D/mode;folder.mkdir()
        path=folder/e['file'];F.write_mesh_ply(path,p,f,col)
        v2,f2,c2=F.read_ascii_mesh_ply(path)
        assert np.array_equal(f,f2) and np.array_equal(c2,col) and np.isfinite(v2).all()
        ratio=check(v,f,v2)
        row=dict(s=s,u=u,file=path.name,sha256=F.sha(path),old=e['sha256'],vertices=len(v),faces=len(f),min_dot_ratio=ratio,changed=int(np.any(v2!=v,axis=1).sum()),scale=t['scale'])
        print(mode,row['changed'],ratio,flush=True)
        F.output(folder/'lock.json',dict(parent=F.sha(source),method=mode,primary='joint',seed=0,script=F.sha(Path(__file__)),vessel=F.sha(Path(vessel.__file__)),sample=F.sha(fp.Q/'inputs.json'),U=U.tolist(),radius=R,center=c.tolist(),height=height.tolist(),target=target,delta=delta.tolist(),train=train,held=held,overrides=[row]))
        out[mode]=F.sha(folder/'lock.json')
    F.output(D/'locked.json',out)
if __name__=='__main__':fit()
