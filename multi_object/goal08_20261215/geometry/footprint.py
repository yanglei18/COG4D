"""Fit a single oriented cuboid proxy on the table plane to a track of RGB contours.
Use it to correct the prior mesh, never to change sampled evaluation surfaces.
"""
from source8 import *
import cv2
cv2.setNumThreads(1)
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import itertools,os
from concurrent.futures import ProcessPoolExecutor
Q=D/'samples';info=read(Q/'inputs.json')
assert info['src']==sha(D/'prepare.py') and info['project']==sha(D/'project.py') and info['source']==sha(D/'source8.py')
planes={p['s']:p for p in info['planes']}
meta={(r['s'],r['u']):r for r in info['rows']}
def load(key):
    r=meta[key]
    return np.load(checked(Q/r['file'],r['sha256']))
def samples(z,i):
    uv=z['u'+str(i)]
    return np.column_stack(((uv+.5)/[1920,1080],np.ones(len(uv))))@z['K']
def yaw(a):
    c,s=np.cos(a),np.sin(a)
    return np.asarray([[c,-s,0],[s,c,0],[0,0,1.]])
def orient(X):
    P=basis(X);P[:,2]*=np.sign(np.linalg.det(P))
    x=X@P
    def ext(t):return np.quantile(t,[.002,.998],axis=0)
    def area(t):return np.prod(np.diff(ext(t),axis=0))
    a=min(np.deg2rad(np.arange(-45,45)),key=lambda angle:area(x[:8192]@yaw(angle)))
    P=P@yaw(a);low,high=ext(X@P)
    return P,P@((low+high)/2),high-low
def camera_axes(n):
    a=np.array([1.,0.,0.]);a-=n*(a@n);a/=np.linalg.norm(a)
    return np.column_stack([a,np.cross(n,a),n])
corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
ang=np.linspace(0,2*np.pi,48,endpoint=False)
axis=np.array([np.cos(ang),np.sin(ang)])
def rim(x):
    return (x[:,:2]/x[:,2:]@axis).max(0)
def qcenter(h):
    return axis@h/24.
def candidate(key):
    s,u=key;t=scenes[s][u]
    r=record(s,u)
    v,f,col=read_ascii_mesh_ply(source[key])
    x=sample_mesh_surface(v,f,32768,stable_seed(0,u))*t['scale']
    P,center,d=orient(x)
    if d[2]>.45*d[1] or min(d[:2])/max(d[:2])<.55:return r
    model=(x-center)@P
    err=np.median(abs(.5-np.max(abs(model/d),axis=1)))
    if err>.09:return r
    n=np.array(planes[s]['n']);C=camera_axes(n)
    frames=[]; cos=[];elevation=[]
    z=load(key)
    for i,pts,R,c in observations(s,u,t):
        if 'u'+str(i)not in z or len(pts)<512:continue
        conf=abs(n@R@P[:,2]); cos.append(conf)
        depth=pts@n; elevation.append(np.median(depth))
        h=rim(samples(z,i));y=R@center+c
        W=R@P
        frames.append((i,h,y,W,R,c,pts[:512],conf))
    if len(frames)<20 or np.median(cos)<.88 or np.std(elevation)>.10*max(d):return r
    # Detect the stable top surface from the central part of the observed depth histogram.
    even=[q for q in frames if q[0]//10%2==0];odd=[q for q in frames if q[0]//10%2!=0]
    if min(len(even),len(odd))<10:return r
    top=np.median([np.quantile(q[-2]@n,.27) for q in even])
    factor=np.median(d[:2])
    # A stable thin support backprojects to an almost constant 2D rectangle on its top plane.
    footprint=[];seed_yaw={}
    for i,h,y,W,R,c,pts,_ in frames:
        rays=samples(z,i)@C
        xy=(rays[:,:2]*top/rays[:,2:]).astype('f4')
        (cx,cy),(a,b),angle=cv2.minAreaRect(xy)
        theta=np.deg2rad(angle+(90 if b>a else 0))
        seed_yaw[i]=theta
        if i//10%2==0:footprint.append([max(a,b),min(a,b)])
    spans=np.median(footprint,0)
    stability=np.std(footprint,axis=0)/spans
    thin=bool(np.max(stability)<.055 and d[2]<.3*d[1])
    pri=d.copy()
    if thin:
        # Perspective enlarges a box's footprint along the viewing direction.
        pri[:2]=spans
        pri[2]=min(pri[2],.15*pri[1])
    # Initialize each yaw at a globally searched projected width, independent of mask order.
    def fit(q,dim,possible=None):
        i,h,y,W,R,c,pts,_=q
        init=np.arctan2(C[:,1]@W[:,0],C[:,0]@W[:,0])
        uv=qcenter(h)
        sign=np.sign(n@W[:,2])
        H=np.diag([1.,sign,sign])
        a=np.r_[uv,1.];y0=a*((top+dim[2]/2)/(n@a))
        noise=.02*factor
        def encode(t):
            w=init+t[0]
            Y=y0+C@np.array([t[1]*factor,t[2]*factor,t[3]*noise])
            return C@yaw(w)@H,Y
        def residual(t):
            w,Y=encode(t)
            pred=rim((corners*dim)@w.T+Y)
            return np.r_[(pred-h)*y0[2]/noise,t[3]*2,t[1:3]*2]
        def cost(r):
            return np.mean(np.sqrt(1+r*r)-1)
        scores=[]
        target=(seed_yaw[i]-init+np.pi/2)%np.pi-np.pi/2
        for a in np.r_[np.linspace(-np.pi/2,np.pi/2,37,endpoint=False),target]:
            x0=np.array([a,0.,0.,0.])
            w,Y=encode(x0);b=rim((corners*dim)@w.T+Y)
            v=np.r_[qcenter(h-b),0.]*Y[2]
            x0[1:3]=C[:,:2].T@(v-y0*(v@n)/(y0@n))/factor
            scores.append((cost(residual(x0))+.025*np.abs(a),x0))
        init0=min(scores,key=lambda x:x[0])[1]
        res=least_squares(residual,init0,loss='soft_l1',f_scale=1.,max_nfev=18)
        w,Y=encode(res.x)
        return w,Y,float(cost(res.fun)),float(init+res.x[0])
    dims=pri.copy()
    # Estimate dimensions shared across frames by linearizing perspective support, IRLS.
    for j in range(5):
        M=[];rhs=[]; penalties=[]
        for q in even[::2]:
            i,h,y,W,R,c,pts,_=q
            w,Y,loss,angle=fit(q,dims)
            planes2=np.column_stack([axis.T,-h])
            L=planes2@w
            M.append(np.abs(L)*.5);rhs.append(-planes2@Y)
        M=np.vstack(M);rhs=np.concatenate(rhs)
        def residual(x):
            return np.r_[(M@(pri*x)-rhs)/(.02*factor),np.sqrt(len(rhs))*(x-1)*[.24,.24,.3]]
        dims=pri*least_squares(residual,dims/pri,bounds=([.7,.7,.6],[1.45,1.45,1.35]),loss='soft_l1').x
    poses=t['poses'].copy()
    before=[];after=[];costs=[];test=[]
    alt=(((x-center)@P)*(dims/d))@P.T+center
    trees=[cKDTree(a)for a in [x,alt]]
    for q in frames:
        i,h,y,W,R,c,pts,confidence=q
        w,Y,loss,angle=fit(q,dims)
        U=w@P.T;b=Y-U@center
        def score(a,S,t,j):
            p0=a[:8192]@S.T+t
            err=np.mean(np.minimum(abs(rim(p0)-h)*np.median(pts[:,2]),factor*.15))
            distance=trees[j].query((pts-t)@S)[0]
            return np.array([err,np.mean(np.minimum(distance,.14*factor))])
        e0=score(x,R,c,0);e1=score(alt,U,b,1)
        before.append(e0);after.append(e1);costs.append(loss)
        if i//10%2==1:test.append([sum(e0),sum(e1)])
        if sum(e1)<sum(e0)*1.15:
            T=z['T'+str(i)];h0=T[:3,:3]
            a,_,b0=np.linalg.svd(h0@U)
            poses[str(i)]=dict(rotation=(a@b0).tolist(),translation=(T[:3,3]+h0@b).tolist())
    a,b=np.array(test).T
    accept=np.median(b)<.95*np.median(a) and np.mean(b<a)>=.65
    print(s,t['label'],np.round(d,3),np.round(dims/d,3),round(top,3),np.round(np.median(before,axis=0),5),np.round(np.median(after,axis=0),5),round(np.mean(b<a),3),bool(accept),flush=True)
    row=dict(accepted=bool(accept),center=center.tolist(),basis=P.tolist(),size=d.tolist(),factor=(dims/d).tolist(),level=float(top),held=np.array(test).tolist(),before=np.array(before).tolist(),after=np.array(after).tolist(),cost=costs)
    r.update(row,thin=thin,initial=pri.tolist(),stability=stability.tolist())
    out=D/'footprint'/(s+'_'+u+'.ply')
    pts=v.astype(float)*t['scale']
    new=(((pts-center)@P)*(dims/d))@P.T+center
    write_mesh_ply(out,new/t['scale'],f,col)
    pp=out.with_suffix('.json')
    output(pp,poses)
    r.update(file=out.name,sha256=sha(out),posefile=pp.name,posehash=sha(pp))
    return r
if __name__=='__main__':
    (D/'footprint').mkdir()
    with ProcessPoolExecutor(8)as pool:rows=list(pool.map(candidate,keys))
    lock('footprint',rows,__file__,inputs=sha(Q/'inputs.json'))
