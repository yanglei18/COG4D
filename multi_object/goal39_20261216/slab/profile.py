"""Recover parallel faces from a full canonical mesh without using evaluator information."""
import numpy as np
from cog4d.grounding.footprint import _orient

def fit(pts):
    u,c,d=_orient(pts)
    if d.min()<=0 or d[2]>.46*d[:2].min() or d[:2].min()<.54*d[:2].max():return
    p=2*((pts-c)@u)/d
    # Two supported layers across the central 80% of the rectangular footprint.
    cells=np.floor(p[:,:2]*5+4).astype(int)
    rows=[]
    for i in range(8):
        for j in range(8):
            z=p[(cells[:,0]==i)&(cells[:,1]==j),2]
            if len(z)<30:continue
            lo,q1,mid1,mid2,q3,hi=np.percentile(z,[10,25,40,60,75,90])
            if q3-q1<.7 or mid2-mid1<.42*(q3-q1) or hi-lo>1.4*(q3-q1):continue
            rows.append(((i-3.5)/5,(j-3.5)/5,q1,q3))
    if len(rows)<56:return
    rows=np.asarray(rows)
    xy=rows[:,:2]
    levels=rows[:,2:]
    gap=np.diff(levels).ravel()
    if np.median(abs(gap/np.median(gap)-1))>.12:return
    # A shared plane slope, separate offsets. Keep mean layer positions and tilt.
    plane=np.column_stack([np.ones(len(xy)),xy])
    mid=levels.mean(1)
    coeff=np.linalg.lstsq(plane,mid,rcond=None)[0]
    for _ in range(4):
        residual=mid-plane@coeff
        weight=1/np.hypot(residual,.04)
        coeff=np.linalg.lstsq(plane*weight[:,None],mid*weight,rcond=None)[0]
    width=float(np.median(gap))*.5
    disp=abs(levels-plane@coeff[:,None]-np.array([-width,width]))
    if np.percentile(disp,95)>.45*width:return
    return u,c,d,coeff,width,dict(cells=len(rows),median=float(np.median(disp)),p95=float(np.percentile(disp,95)),ratio=width)

def rectify(v,description,strength=.65):
    """Smooth monotone edit in normalized distance around both fitted faces."""
    u,c,d,coeff,w,_=description
    q=2*((v-c)@u)/d
    mid=q[:,:2]@coeff[1:]+coeff[0]
    z=(q[:,2]-mid)/w
    # tanh saturates on the large faces. Its positive derivative preserves layer order.
    a=(np.tanh(3*z)/np.tanh(3)-z)
    a=np.clip(a,-.36,.36)
    return v + (strength*w*d[2]/2*a[:,None])*u[:,2]

def safety(v,x,f):
    def normals(vertices):
        a,b,c=vertices[f].astype(float).transpose(1,0,2)
        return np.cross(b-a,c-a)
    old=normals(v)
    new=normals(x)
    good=np.linalg.norm(old,axis=1)>1.e-12
    dot=np.sum(old[good]*new[good],axis=1)/np.sum(old[good]**2,axis=1)
    return float(dot.min())
