"""Track-wide silhouette fit, using only projected points and calibrated input contours."""
import numpy as np
from scipy.spatial import ConvexHull

angles=np.arange(64)*np.pi/32
dirs=np.column_stack([np.cos(angles),np.sin(angles)])

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-9)

def basis(n):
    a=np.eye(3)[abs(n).argmin()]
    u=unit(np.cross(n,a))
    return np.column_stack([u,np.cross(n,u),n])

def section(x):
    c=np.median(x,axis=0)
    for _ in range(9):
        l=x-c
        r=np.linalg.norm(l,axis=1)
        m=np.median(r)
        w=1/(1+((r-m)/max(m*.1,.0001))**2)
        c+=np.linalg.lstsq(unit(l)*w[:,None],(r-m)*w,rcond=.01)[0]
    return c,m,np.median(abs(r-m))/max(m,.00001)

def polar(x,sky):
    Y=basis(sky)
    for _ in range(4):
        pts=x@Y
        lo,hi=np.percentile(pts[:,2],[.2,99.8])
        h=hi-lo
        t=(pts[:,2]-lo)/h
        samples=[]
        for z in [.23,.34,.45,.56,.67,.78]:
            a=pts[abs(t-z)<.065,:2]
            if len(a)<60:continue
            center,r,err=section(a)
            samples.append([z,*center,r,err])
        if len(samples)<5:return
        data=np.array(samples)
        drift,offset=np.linalg.lstsq(np.column_stack([data[:,0]-.5,np.ones(len(data))]),data[:,1:3],rcond=None)[0]
        if _<3:Y=basis(unit(Y@np.r_[drift,h]))
    r=np.median(data[:,3])
    q=np.median(data[:,4])
    if not .78<h/(2*r)<4. or q>.085 or Y[:,2]@sky<.86:return
    c=Y@np.r_[offset,(lo+hi)/2]
    z=(x-c)@Y
    cover=np.mean(np.linalg.norm(z[:,:2],axis=1)<r*1.23)
    if cover<.76:return
    return Y,c,h,r,q

def describe(x,axes,c,d,n,R):
    if len(R)<30:return
    sky=unit(np.median(-R.transpose(0,2,1)@n,axis=0))
    if np.median((R@sky)@(-n))<.92:return
    flat=np.median(abs((abs((x-c)@axes)*2/d).max(1)-1))
    if d[2]<=.45*min(d[:2]) and min(d[:2])>.55*max(d[:2]) and (flat<.11 or (flat<.22 and d[2]<.22*min(d[:2]))):
        j=abs(axes.T@sky).argmax()
        if abs(axes[:,j]@sky)<.92:return
        k=next(i for i in range(3)if i!=j)
        U=axes[:,[k,3-j-k,j]].copy()
        if U[:,2]@sky<0:U[:,2]*=-1
        U[:,1]=np.cross(U[:,2],U[:,0])
        return 'prism',U,c,d[k]
    if d.min()>.79*d.max():return
    p=polar(x,sky)
    if p is not None:
        U,C,h,r,q=p
        return 'axial',U,C,h

def contour_rays(uv,K):
    if len(uv)<20 or (uv.min(0)<2).any() or (uv.max(0)>=[1918,1078]).any():return
    rays=np.column_stack([(uv+.5)/[1920,1080],np.ones(len(uv))])@K
    h=((rays[:,:2]/rays[:,2:])@dirs.T).max(0)
    return h if (h[:32]+h[32:]).min()>.01 else None

def fit(local,W,C,h,kind,free):
    # The projected silhouette is the support of the real mesh, including the handle.
    N=len(W)
    angular=kind=='prism'
    k=2 if angular else 1
    a=np.zeros((N,k));phi=np.zeros(N)
    cen=C.copy()
    width=np.max(h[:,:32]+h[:,32:],axis=1)[:,None]
    def render():
        si,co=np.sin(phi)[:,None],np.cos(phi)[:,None]
        X=W[:,:,0]*co+W[:,:,1]*si
        Y=W[:,:,1]*co-W[:,:,0]*si
        return np.stack((X,Y,W[:,:,2]),axis=2)
    A=render()
    # Fixed-size batches keep the active-vertex Jacobian memory bounded.
    def system(A):
        E=[];J=[]
        for s in range(0,N,10):
            ix=slice(s,s+10)
            M=A[ix].copy()
            M[:,:,-k:]*=np.exp(a[ix])[:,None,:]
            V=local@M.transpose(0,2,1)+cen[ix,None,:]
            hxy=V[:,:,:2]/np.maximum(V[:,:,2:],.02)
            proj=hxy@dirs.T
            ind=proj.argmax(1)
            pick=np.arange(len(V))[:,None]
            value=proj[pick,ind,np.arange(len(dirs))]
            den=V[pick,ind,2].clip(.02)*width[ix]
            dr=np.concatenate((np.broadcast_to(dirs,(len(V),*dirs.shape)),-value[:,:,None]),axis=2)/den[:,:,None]
            row=local[ind]
            shape=(dr@M)*row
            yaw=(dr@A[ix][:,:,[1,0]])*row[:,:,:2]*[1,-1]
            yaw[:,:,1]*=np.exp(a[ix,:1]) if angular else 1
            jac=[dr]
            if angular:jac.append(yaw.sum(2,keepdims=True))
            if free:jac.append(shape[:,:,-k:])
            E.append((value-h[ix])/width[ix]);J.append(np.concatenate(jac,axis=2))
        return np.vstack(E),np.vstack(J)
    for it in range(15):
        e,j=system(A)
        sigma=max(.008,.055*(.78**it))
        w=1/(1+(e/sigma)**2)
        jt=(w[:,:,None]*j).transpose(0,2,1)
        lhs=jt@j+np.eye(j.shape[-1])*max(.0003,.04*.68**it)
        rhs=-(jt@e[:,:,None])[:,:,0]
        if free:
            lhs[:,-k:,-k:]+=.02*np.eye(k)
            rhs[:,-k:]-=.02*a
        step=np.linalg.solve(lhs,rhs[:,:,None])[:,:,0]
        step/=np.maximum(abs(step).max(1,keepdims=True)/.22,1)
        cen+=step[:,:3]
        if angular:phi=np.clip(phi+step[:,3],-.35,.35)
        if free:a=np.clip(a+step[:,-k:],-.35,.35)
        A=render()
    e,j=system(A)
    return np.mean(np.log1p((e/.008)**2),axis=1),a

def estimate(x,axes,c,d,n,R,T,idx,masks,skip):
    model=describe(x,axes,c,d,n,R)
    if model is None:return dict(reason='no support')
    kind,U,C,size=model
    X=(x-C)@U/size
    X=X[ConvexHull(X).vertices]
    W=R@U
    valid=(W[:,:,2]@(-n))>.9
    # Gravity fixes tilt. Handle direction remains fixed in each input frame.
    xx=unit(W[:,:,0]-(W[:,:,0]@n)[:,None]*n)
    W=np.stack((xx,np.cross(-n,xx),np.broadcast_to(-n,xx.shape)),axis=2)
    if len(X)>900:
        p=np.arange(1024);a=p*np.pi*(3-np.sqrt(5));z=(p+.5)/512-1
        r=np.sqrt(1-z*z)
        X=X[np.unique((X@np.stack((r*np.cos(a),r*np.sin(a),z))).argmax(0))]
    K=masks['K']
    support=[];ids=[]
    for j,i in enumerate(idx):
        if i in skip or not valid[j] or 'u'+str(i) not in masks:continue
        o=contour_rays(masks['u'+str(i)],K)
        if o is None:continue
        ids.append(j);support.append(o)
    rec=dict(reason='too few frames',kind=kind,count=len(ids),U=U.tolist(),center=C.tolist())
    if len(ids)<30:return rec
    W=W[ids];T=(T[ids]+R[ids]@C)/size;h=np.array(support)
    train=(idx[ids]//10)%3!=1
    test=~train
    if train.sum()<18 or test.sum()<8:return rec
    rec.update(train=idx[ids][train].tolist(),test=idx[ids][test].tolist())
    loss,a=fit(X,W[train],T[train],h[train],kind,True)
    good=(loss<2)&(abs(a).max(1)<.34)
    if good.sum()<12:return dict(**{**rec,'reason':'weak fit'},ngood=int(good.sum()))
    delta=np.median(a[good],axis=0)
    mad=float(np.max(np.median(abs(a[good]-delta),axis=0)))
    s=np.ones(3);s[-len(delta):]=np.exp(delta)
    s/=np.prod(s)**(1/3)
    def quality(z):return fit(z,W[test],T[test],h[test],kind,False)[0]
    old,new=quality(X),quality(X*s)
    win=float(np.mean(new<old)); ratio=float(np.median(new/old.clip(1.e-9)))
    ok=mad<.125 and abs(delta).max()<.27 and win>=.60 and ratio<.95
    rec.update(factors=s.tolist(),ngood=int(good.sum()),win=win,ratio=ratio,mad=mad,
               old=float(np.median(old)),new=float(np.median(new)),reason='accepted' if ok else 'weak validation')
    return rec
