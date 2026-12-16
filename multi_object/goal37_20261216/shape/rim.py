"""Metric-free inverse projection of a circular aperture and the tangent of its lower wall."""
import numpy as np
import cv2

def circle(center,axes,radii):
    A=axes@np.diag(1/np.square(radii))@axes.T
    M=np.eye(3);M[:2,2]=-center
    Q=M.T@np.block([[A,np.zeros((2,1))],[np.zeros((1,2)),-np.ones((1,1))]])@M
    l,V=np.linalg.eigh(Q)
    assert l[0]<0<l[1]<=l[2]
    a,b=np.sqrt([(l[2]-l[1])/(l[2]-l[0]),(l[1]-l[0])/(l[2]-l[0])])
    for sign in (-1.,1.):
        n=a*sign*V[:,2]+b*V[:,0]
        c=np.linalg.solve(Q,n)
        c*=np.sign(c[2])*np.sqrt(-l[1]/(c@Q@c))
        if c@n>0:n=-n
        yield c,n

def rim(img,mask,K):
    y,x=np.nonzero(mask)
    if len(x)<2000 or min(x.min(),y.min(),1919-x.max(),1079-y.max())<3:return
    top,left=y.min(),x.min()
    m=mask[top:y.max()+1,left:x.max()+1].astype(bool)
    a=img[top:y.max()+1,left:x.max()+1].astype(float)
    white=(m & (a.min(2)>68)& (a.min(2)>.54*a.max(2))).astype('uint8')
    white=cv2.morphologyEx(white,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    def rays(uv):
        p=np.column_stack(((uv+[left+.5,top+.5])/[1920,1080],np.ones(len(uv))))@K
        return p[:,:2]/p[:,2:]
    contours,_=cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return
    cs=max(contours,key=cv2.contourArea)
    if cv2.contourArea(cs)<.13*len(x):return
    raw=rays(cs[:,0,:])
    hull=cv2.convexHull(raw.astype('float32'))[:,0]
    if len(hull)<15:return
    for k in range(3):
        xy,dims,ang=cv2.fitEllipse(hull.astype('float32'))
        r=np.array(dims)/2; xy=np.array(xy)
        if not .21<r.min()/r.max()<.93 or not .025<r.max()<.45:return
        cs0,sn=np.cos(np.radians(ang)),np.sin(np.radians(ang))
        U=np.array([[cs0,-sn],[sn,cs0]])
        param=(raw-xy)@U/r
        res=np.abs(np.linalg.norm(param,axis=1)-1)
        pick=res<(.045 if k==0 else .025)
        if pick.sum()<80:return
        hull=raw[pick]
    bins=np.histogram(np.arctan2(*param[pick].T),np.linspace(-np.pi,np.pi,49))[0]
    if np.count_nonzero(bins)<28:return
    c,n=min(circle(xy,U,r),key=lambda p:p[1][1]-xy[1]*p[1][2])
    down=xy*n[2]-n[:2];down/=np.linalg.norm(down)
    if down[1]<.6:return
    side=np.array([down[1],-down[0]])
    border=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    allp=rays(np.vstack(border)[:,0])
    loc=(allp-xy)@np.stack([side,down],axis=1)/r.max()
    body=allp[abs(loc[:,0])<1.18]
    if len(body)<70:return
    def support(delta):
        direction=down*np.cos(delta)+side*np.sin(delta)
        line=np.r_[direction,-(body@direction).max()]
        plane=line@n
        return line@c,np.linalg.norm(line-plane*n),plane
    # Side tangent support at rim level, using the side opposite the extension.
    grip_sign=1 if abs(loc[:,0].max())>abs(loc[:,0].min()) else -1
    e,h,g=support(-grip_sign*np.pi/2)
    radius=-e/h
    if not .975<radius<1.12:return
    heights=[]
    for rad in np.linspace(-.49,.49,13):
        e,h,g=support(rad)
        if g<-.3:heights.append((e+radius*h)/g/radius)
    if len(heights)<8:return
    depth=np.median(heights)
    if not .12<depth<1.2 or np.std(heights)>.04:return
    tip=np.column_stack((allp,np.ones(len(allp))))
    scale=(n@c)/(tip@n)
    length=np.linalg.norm(tip*scale[:,None]-c,axis=1)
    end=np.percentile(length,99.7)/radius
    return dict(height=depth,radius=radius,reach=end,coverage=int(np.count_nonzero(bins)),scatter=np.std(heights),
                normal=n.tolist(),center=c.tolist(),angle=r.min()/r.max(),cx=xy[0],cy=xy[1])
