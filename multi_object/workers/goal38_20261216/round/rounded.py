"""Recover height from silhouette tangencies for a circular vessel with a rounded base."""
import numpy as np
from scipy.optimize import least_squares

def observations(measures,skip):
    values=[]
    for t in measures:
        e=t['estimate']
        if not e or t['i'] in skip:continue
        c=np.asarray(e['center'])/e['radius']
        n=np.asarray(e['normal'])
        if not np.isclose(np.linalg.norm(n),1):continue
        z=-n@c
        r=np.linalg.norm(c+z*n)
        h=e['height']
        if z<=0 or r<=1 or not np.isfinite(z+r+h) or h<=0:continue
        slope=(z+h)/(r-1)
        values.append((t['i'],1+slope-np.hypot(1,slope),h))
    return np.array(values).reshape(-1,3)
def estimate(values,prior):
    if len(values)<24 or not np.isfinite(values).all() or not .1<prior<1.5:return
    valid=(values[:,0]//10)%3==1
    fit=values[~valid]
    test=values[valid]
    if len(fit)<16 or len(test)<8 or np.ptp(fit[:,1])<.16:return
    a=fit[:,1];obs=fit[:,2]
    def residual(p):return p[0]-p[1]*a-obs
    opt=least_squares(residual,[np.median(obs),.1],loss='soft_l1',f_scale=.012)
    h,r=opt.x
    if not opt.success or not (.03<r<min(.6,h) and .6<h/prior<1.4):return
    old=np.abs(test[:,2]-np.median(obs))
    new=np.abs(h-r*test[:,1]-test[:,2])
    if np.mean(new<old)<.65 or np.median(new)>.75*np.median(old):return
    return dict(height=float(h),curve=float(r),before=float(np.median(old)),after=float(np.median(new)),
                wins=int(np.sum(new<old)),held=test[:,0].astype(int).tolist(),train=fit[:,0].astype(int).tolist())
def deform(points,top,ratio):
    # The handle and rim are anchored. Use a narrow smooth transition only below the rim.
    if not .6<ratio<1.4:raise ValueError('unsafe height ratio')
    x=points.copy().astype(float)
    distance=top-x[:,2]
    weight=np.clip(distance/.2,0,1)
    x[:,2]-=(ratio-1)*distance*(weight**2*(3-2*weight))
    return x
