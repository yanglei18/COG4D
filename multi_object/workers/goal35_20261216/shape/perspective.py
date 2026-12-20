"""Fit cuboid proportions from calibrated single-camera silhouettes and a shared up vector."""
from itertools import product
import numpy as np

SIGNS = np.asarray(list(product((-.5,.5),repeat=3)))

def basis(W, n):
    score = np.abs(n @ W)
    k = int(np.argmax(np.median(score,axis=0)))
    j = next(i for i in range(3) if i != k)
    perm = [j, 3-j-k, k]
    x = W[:,:,j] - (W[:,:,j]@n)[:,None]*n
    x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    return perm, x, np.cross(n,x), score[:,k]

def fit(dirs,h,n,X,Y,C,ratios,free):
    """Pinhole support residual. Fit 3-D center, yaw and optionally 2 log ratios."""
    count = len(h)
    z = np.broadcast_to(n,X.shape)
    cx = C.copy()
    b = np.broadcast_to(np.log(ratios),(count,2)).copy()
    phi = np.zeros((count,1))
    idx = np.arange(count)[:,None]
    width = (h[:,:len(dirs)//2]+h[:,len(dirs)//2:]).max(1)[:,None]
    eye = np.eye(6 if free else 4)
    for it in range(23):
        co,si=np.cos(phi),np.sin(phi)
        x,y = co*X+si*Y,co*Y-si*X
        R = np.stack([x,y*np.exp(b[:,0:1]),z*np.exp(b[:,1:2])],axis=1)
        V = SIGNS@R + cx[:,None,:]
        support = (V[:,:,:2]/np.maximum(V[:,:,2:],.08)) @ dirs.T
        j = support.argmax(axis=1)
        predicted = np.take_along_axis(support,j[:,None,:],1)[:,0]
        e = (predicted-h)/width
        if it == 22:break
        den = np.maximum(V[idx,j,2],.08)*width
        dr = np.concatenate([np.broadcast_to(dirs,(count,*dirs.shape)),-predicted[:,:,None]],axis=2)/den[:,:,None]
        T = SIGNS[j]
        A = dr@np.stack([y,-x*np.exp(b[:,0:1])],axis=2)
        yaw = np.sum(A*T[:,:,:2],axis=2,keepdims=True)
        J = np.concatenate([dr,yaw],axis=2)
        if free:
            J = np.concatenate([J,(dr@R[:,1:].transpose(0,2,1))*T[:,:,1:]],axis=2)
        sigma = max(.006,.06*(.83**it))
        w = 1/(1+(e/sigma)**2)
        wt = (J*w[:,:,None]).transpose(0,2,1)
        damping = max(.00002,.01*(.75**it))
        lhs = wt@J + damping*eye
        rhs = -(wt@e[:,:,None])
        if free:
            lhs[:,4:,4:] += .0002*np.eye(2)
            rhs[:,4:,0] -= .0002*(b-np.log(ratios))
        step = np.linalg.solve(lhs,rhs)[:,:,0]
        step /= np.maximum(1,np.abs(step).max(1,keepdims=True)*2)
        cx += step[:,:3]
        cx[:,2]=np.clip(cx[:,2],1.3,16)
        phi += step[:,3:4]
        if free:b = np.clip(b+step[:,4:],np.log(.025),np.log(2.0))
    cost = np.mean(np.log1p((e/.006)**2),axis=1)
    return np.exp(b),cost,cx,phi[:,0],np.median(np.abs(e),axis=1)

def estimate(i,W,C,h,n,dirs,d):
    perm,X,Y,up = basis(W,n)
    if np.median(up)<.9: return dict(reason='no dominant vertical axis')
    lengths=d[perm]
    r=lengths[1:]/lengths[0]
    start = C/lengths[0]
    train = ((i//10)%3!=1)&(up>.85)
    test = ((i//10)%3==1)&(up>.85)
    if train.sum()<16 or test.sum()<8:return dict(reason='too few reliable frames')
    pred,err,_,angles,med = fit(dirs,h[train],n,X[train],Y[train],start[train],r,True)
    ok = (med<.015)&(np.abs(angles)<.6)&(err<2)
    if ok.sum()<12:return dict(reason='insufficient fits',kept=int(ok.sum()))
    r2=np.median(pred[ok],axis=0)
    mad=np.median(abs(pred[ok]/r2-1),axis=0)
    def loss(v):
        return fit(dirs,h[test],n,X[test],Y[test],start[test],v,False)[1]
    old,new=loss(r),loss(r2)
    win=float(np.mean(new<old))
    rel=float(np.median(new/np.maximum(old,1e-9)))
    factors=np.ones(3)
    factors[perm[1:]]=r2/r
    # Keep the sum of the two longest axes in the same scale.
    factors *= np.sum(d[:2])/np.dot(factors[:2],d[:2])
    reason='accepted'
    if mad.max()>.16 or (factors<.4).any() or (factors>1.65).any():reason='unstable ratios'
    elif rel>.95 or win<.60:reason='no consistent improvement on holdout'
    return dict(reason=reason,kept=int(ok.sum()),train=int(train.sum()),test=int(test.sum()),perm=perm,
                initial=r.tolist(),estimated=r2.tolist(),mad=mad.tolist(),factors=factors.tolist(),
                loss_old=float(np.median(old)),loss_new=float(np.median(new)),relative=rel,win=win,
                median_angle=float(np.median(angles[ok])))
