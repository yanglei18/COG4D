"""A canonical shape update from multiframe silhouette tangents and visible 3D evidence."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
a = 2*np.pi*np.arange(32)/32
normals = np.stack([np.cos(a),np.sin(a)],axis=1)
def usable(x):
    return x[np.isfinite(x).all(axis=1)&(x[:,2]>0)]
def edges(x):
    xy=x[:,:2]/x[:,2:]
    values=xy@normals.T
    count=max(3,int(.006*len(x)))
    ix=np.argpartition(values,-count,axis=0)[-count:,:]
    pts=x[ix].mean(0)
    return pts,np.sum(normals*(pts[:,:2]/pts[:,2:]),axis=1)
def errors(x,frames,size):
    tree=cKDTree(x);out=[]
    for i,o,R,t in frames:
        cam=x@R.T+t
        if np.min(cam[:,2])<=0:
            out.append([size,size]);continue
        rim=edges(cam[:4096])[1]-edges(o)[1]
        d=tree.query((o[:1024]-t)@R)[0]
        out.append([np.mean(np.minimum(d,size*.2)),np.median(o[:,2])*np.mean(np.abs(rim))])
    return np.array(out)
def solve(x,frames,steps=8):
    # Shared affine deformation is diagonal in the initial principal frame.
    center=np.mean(x,axis=0)
    A=np.linalg.eigh(np.cov(x.T))[1][:,::-1]
    q=(x-center)@A
    size=np.linalg.norm(q,axis=1).mean()
    q=q/size
    d=np.zeros(6)
    stats=[]
    for i,o,R,c in frames:
        if len(o)<512 or np.min((q@A.T*size+center)@R[2]+c[2])<=.1*size:continue
        h=edges(o)[1]
        planes=np.column_stack([normals,-h])
        stats.append((planes@R@A,planes@(c+R@center)/size,((o[:512]-c)@R-center)@A/size))
    if len(stats)<10:return A,center,size,d
    for step in range(steps):
        shifted=q*(1+d[:3])+d[3:]
        tree=cKDTree(shifted)
        M=np.zeros((6,6))
        rhs=np.zeros(6)
        for planes,offset,o in stats:
            proj=shifted[:4096]@planes.T
            idx=np.argpartition(proj,-24,axis=0)[-24:]
            extremal=q[idx].mean(0)
            jac=np.column_stack((extremal*planes,planes))
            diff=-offset-np.sum(planes*extremal,axis=1)-jac@d
            # IRLS on contour tangents, cap occluded and detached mask influence.
            wt=np.minimum(1,.06/np.maximum(abs(diff),1e-8))/len(planes)
            M+=jac.T@(wt[:,None]*jac)
            rhs+=jac.T@(wt*diff)
            dist,inds=tree.query(o)
            normals3=(o-shifted[inds])/np.maximum(dist[:,None],1e-8)
            jac=np.column_stack([q[inds]*normals3,normals3])
            wt=np.minimum(1,.05/np.maximum(dist,1e-8))/len(o)
            M+=jac.T@(wt[:,None]*jac)
            rhs+=jac.T@(wt*dist)
        reg=np.diag([.018]*3+[.04]*3)*len(stats)
        stepdir=np.linalg.solve(M+reg,rhs-reg@d)
        d+=.8*stepdir
        d[:3]=np.clip(d[:3],-.25,.35)
        d[3:]=np.clip(d[3:],-.22,.22)
        if np.linalg.norm(stepdir)<1e-4:break
    return A,center,size,d
def deform(points,params):
    A,center,size,d=params
    return (((points-center)@A)*(1+d[:3])+d[3:]*size)@A.T+center
