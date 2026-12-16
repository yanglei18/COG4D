"""Surface motion from front-facing depth and silhouette tangents of the input video."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def ray(K,x,y):
    return np.column_stack(((x+.5)/1920,(y+.5)/1080,np.ones(len(x))))@K

def distance(mask):
    return cv2.distanceTransform(mask,cv2.DIST_L2,5)

def stats(z,m,o,Kinv,extent):
    h=o@Kinv
    nz=(h[:,2]>0)&np.isfinite(h).all(1)
    xy=np.zeros((len(o),2),int)
    xy[nz]=np.rint(h[nz,:2]/h[nz,2:]*[1920,1080]-.5).astype(int)
    x,y=xy.T
    nz&=(x>=3)&(x<1917)&(y>=3)&(y<1077)
    idx=np.flatnonzero(nz)
    x,y=x[idx],y[idx]
    n=z>0
    iou=np.sum(n&m)/max(1,np.sum(n|m))
    core=cv2.erode(m,np.ones((9,9),'u1'))[y,x]>0
    keep=core&(z[y,x]>0)
    x,y=x[keep],y[keep]
    if len(x)<100:return
    residual=o[idx[keep],2]-z[y,x]
    delta=residual-np.median(residual)
    mae=np.mean(np.minimum(abs(delta)/extent,.1))
    return float(iou),float(mae),len(x),x,y,delta

def edge_votes(z,m,R,t,K,extent):
    # Match each visible silhouette generator against the observed signed distance field.
    fg=(z>0).astype('u1')
    mask=fg-cv2.erode(fg,np.ones((3,3),'u1'))
    y,x=np.nonzero(mask)
    ok=(x>4)&(x<1915)&(y>4)&(y<1075)
    y,x=y[ok],x[ok]
    if len(x)<50:return
    lo=np.maximum(np.array([y.min(),x.min()])-40,0)
    hi=np.minimum(np.array([y.max(),x.max()])+41,[1080,1920])
    crop=np.s_[lo[0]:hi[0],lo[1]:hi[1]]
    m1=m[crop]
    if not m1.any() or m1.all():return
    signed=distance(m1)-distance(1-m1)
    edge=cv2.GaussianBlur(fg[crop].astype('f4'),(9,9),1.7)
    gy,gx=np.gradient(edge)
    py,px=y-lo[0],x-lo[1]
    n=unit(np.c_[gx[py,px],gy[py,px]].astype(float))
    val=signed[py,px]-np.sign(signed[py,px])*.5-.5
    radius=np.sqrt(fg.sum()/np.pi)
    # Inward motion is positive. Remove 2D translation and global size error.
    q=np.column_stack((x-x.mean(),y-y.mean()))/radius
    A=np.column_stack((n,(q*n).sum(1)))
    w=np.zeros(3)
    for _ in range(4):
        conf=1/(1+((val+A@w)/max(3,.09*radius))**2)
        w=np.linalg.solve((A.T*conf)@A+np.eye(3)*.1,-(A.T*conf)@val)
    val+=A@w
    keep=(abs(val)<.21*radius)&(np.linalg.norm(n,axis=1)>.5)
    y,x,n,val=y[keep],x[keep],n[keep],val[keep]
    if len(y)<40:return
    z0=z[y,x]
    v=ray(K,x,y)
    # Back-project one pixel normal, remove the component along the viewing ray.
    off=(n/[1920,1080])@K[:2,:]
    view=unit(v)
    off-=view*np.sum(view*off,axis=1)[:,None]
    pos=(z0[:,None]*v-t)@R
    delta=-val[:,None]*z0[:,None]*off@R
    length=np.linalg.norm(delta,axis=1)/extent
    return pos,delta,2.0/(1+(length/.036)**2)

def depth_votes(z,r,R,t,K,extent):
    _,_,_,x,y,d=r
    def at(dx,dy):
        u,v=x+dx,y+dy
        return ray(K,u,v)*z[v,u,None]
    a,b,c,e=at(2,0),at(-2,0),at(0,2),at(0,-2)
    norm=unit(np.cross(a-b,c-e))
    q=ray(K,x,y)
    pos=q*z[y,x,None]
    facing=(norm*q).sum(1)
    good=(np.maximum.reduce([np.abs(v[:,2]-pos[:,2]) for v in (a,b,c,e)])<extent*.04)&(facing>.45)&(abs(d)<extent*.10)
    if good.sum()<80:return
    delta=(d[good]*facing[good])[:,None]*norm[good]@R
    weights=1/(1+(d[good]/(.035*extent))**2)
    return (pos[good]-t)@R,delta,weights

def votes(z,m,o,R,t,K,J,extent):
    r=stats(z,m,o,J,extent)
    if not r or r[0]<.55 or r[1]>.061:return
    e=edge_votes(z,m,R,t,K,extent)
    d=depth_votes(z,r,R,t,K,extent)
    if e is None or d is None:return
    return (r[:3],e,d)

def field(frames,center,extent,depth):
    # Per-frame confidence cap. Aggregate view directions separately from displacement.
    size=(33,33,33);step=extent/26.
    start=center-16*step
    acc=np.zeros((*size,9))
    for j,view,r in frames:
        tmp=np.zeros((*size,9))
        for pts,vec,w in (r[1:] if depth else r[1:2]):
            k=np.rint((pts-start)/step).astype(int)
            ok=np.all((k>0)&(k<32),axis=1)
            v=vec[ok]/extent
            data=np.column_stack((v,np.broadcast_to(view,v.shape),np.linalg.norm(v,axis=1),np.ones(len(v)),np.zeros(len(v))))
            np.add.at(tmp,tuple(k[ok].T),data*w[ok,None])
        tmp/=np.maximum(tmp[...,7:8]/3,1)
        tmp[...,8]=(tmp[...,7]>0)
        acc+=tmp
    smooth=gaussian_filter(acc,(1.25,1.25,1.25,0),mode='constant',truncate=3)
    total=smooth[...,7:8]
    direction=smooth[...,3:6]/(total+1e-8)
    spread=np.sqrt(np.maximum(0,1-np.linalg.norm(direction,axis=3)**2))
    support=total[...,0]/len(frames)
    rel=np.linalg.norm(smooth[...,:3],axis=3)/(smooth[...,6]+1e-10)
    # Use only repeated evidence from visibly different viewpoints.
    gate=np.clip((spread-.07)/.16,0,1)*np.clip((rel-.26)/.36,0,1)*np.clip((support-.004)/.035,0,1)
    raw=smooth[...,:3]/(total+.01*len(frames))
    tangent=gaussian_filter(raw*gate[...,None],(.6,.6,.6,0),mode='constant',truncate=2)
    bound=np.linalg.norm([np.linalg.norm(np.diff(tangent,axis=a),axis=3).max()*26 for a in range(3)])
    tangent*=min(1,.55/max(bound,1.e-8))
    def apply(x):
        loc=((x-start)/step).T
        return extent*np.column_stack([map_coordinates(tangent[...,k],loc,order=1,mode='constant')for k in range(3)])
    return apply,dict(bound=float(bound),active=int((gate>.01).sum()),max_shift=float(np.max(np.linalg.norm(tangent,axis=-1))))
