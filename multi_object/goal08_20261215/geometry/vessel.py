"""Fit a round body with a narrow extension using only the input silhouette and pointmap."""
from planefit import *
def shape(x):
    A=basis(x)
    A[:,0]*=np.sign(np.median(x@A[:,0])-np.mean(x@A[:,0]))
    m=x@A[:,0]; r=np.ptp(x@A[:,1]); p=x[m<m.min()+.25*np.ptp(m)]
    if np.ptp(m)/r<1.6 or len(p)>.12*len(x) or np.ptp(p@A[:,1])>.3*r:return
    body=x[m>m.max()-r];h=basis(body)[:,2];h*=np.sign(np.mean(body@h)-np.median(body@h))
    for k in range(3):
        a=A[:,0]-h*(h@A[:,0]);a/=np.linalg.norm(a)
        U=np.column_stack([a,np.cross(h,a),h])
        l,g=np.quantile(body@U,[.002,.998],axis=0)
        center=U@((l+g)/2);z=(x-center)@U
        if k==2:break
        floor=x[np.linalg.norm(z[:,:2],axis=1)<.36*r]
        if len(floor)<300:return
        h=basis(floor)[:,2]*np.sign(basis(floor)[:,2]@h)
    if g[2]-l[2]>.6*r:return
    # Fix origin on the middle plane of the main vessel. Leave extension attachment continuous.
    return U,center,g-l
def candidate(key):
    s,u=key;t=scenes[s][u];r=record(s,u)
    v,f,col=read_ascii_mesh_ply(source[key])
    x=sample_mesh_surface(v,f,32768,stable_seed(0,u))*t['scale']
    res=shape(x)
    if res is None:return r
    U,center,dim=res
    z=(x-center)@U
    rad=np.mean(dim[:2])*.5
    # Approximate projection extrema with a hull coreset, not a fitted replacement surface.
    hull=z[ConvexHull(z).vertices]
    ids=np.linspace(0,len(hull)-1,min(len(hull),600)).astype(int)
    verts=hull[ids]
    cache=load(key)
    frames=[]
    for i,pts,R,c in observations(s,u,t):
        if 'u'+str(i)not in cache or len(pts)<512: continue
        h=rim(samples(cache,i));y=R@center+c
        W=R@U
        frames.append((i,h,y,W,pts[:768]))
    if len(frames)<20:return r
    def move(z,params):
        delta=(np.maximum(0,-z[:,0]-rad)*params[2])
        return z*[1+params[0],1+params[0],1+params[1]]-delta[:,None]*[1.,0.,0.]
    def fit(q,params,seed):
        i,h,y,W,pts=q
        model=move(verts,params)
        # Camera translation in image plane, depth offset in units of radius.
        def encode(t):
            w=Rotation.from_rotvec(t[:3]).as_matrix()@W
            Y=y*(1+t[5]*rad/y[2])+np.r_[t[3:5]*rad,0.]
            return w,Y
        noise=.034*rad
        def residual(t):
            w,Y=encode(t)
            diff=(rim(model@w.T+Y)-h)*y[2]/noise
            return np.r_[diff,t[:3]/.17,t[3:5]/.25,t[5]/.11]
        res=least_squares(residual,seed,loss='soft_l1',max_nfev=18)
        w,Y=encode(res.x)
        return w,Y,res.x,np.mean(abs(res.fun[:48]))
    init=np.zeros(3)
    train=frames[::4]
    seeds=[np.zeros(6)for _ in train]
    for j in range(6):
        planes2=[];baseline=[];depth=[]
        for m,q in enumerate(train):
            w,Y,p0,err=fit(q,init,seeds[m]);seeds[m]=p0
            i,h,y,W,pts=q
            L=np.column_stack([axis.T,-h])
            # Linearize active support vertices for all 48 tangent directions.
            a=L@w
            ids=(a@move(verts,init).T).argmax(1)
            V=verts[ids]
            planes2.append(np.c_[np.sum(a[:,:2]*V[:,:2],axis=1),a[:,2]*V[:,2],-a[:,0]*np.maximum(0,-V[:,0]-rad)])
            baseline.append((a*V).sum(1)+L@Y)
        M=np.vstack(planes2);d=np.concatenate(baseline)
        def obj(t):return np.r_[(M@t+d)/(.034*rad),np.sqrt(len(d))*(t/[.25,.6,.6])*.22]
        init=least_squares(obj,init,loss='soft_l1',bounds=([-.18,-.4,-.24],[.18,.4,.24])).x
    alt=move(z,init)@U.T+center
    trees=[cKDTree(a)for a in [x,alt]]
    poses=t['poses'].copy();diag=[]
    for q in frames:
        i,h,y,W,pts=q
        w,Y,seed,err=fit(q,init,np.zeros(6))
        R=w@U.T;b=Y-R@center
        def score(a,S,o,j):
            dist=trees[j].query((pts-o)@S)[0]
            return np.array([np.median(abs(rim(a@S.T+o)-h))*y[2],np.median(dist)])
        e0=score(x,W@U.T,y-W@U.T@center,0)
        e1=score(alt,R,b,1)
        ok=np.sum(e1)<np.sum(e0)*1.1 and np.linalg.norm(seed[:3])<.6
        diag.append([i,*e0,*e1,err,float(ok)])
        if ok:
            T=cache['T'+str(i)];a,_,b0=np.linalg.svd(T[:3,:3]@R)
            poses[str(i)]=dict(rotation=(a@b0).tolist(),translation=(T[:3,3]+T[:3,:3]@b).tolist())
    print(s,t['label'],len(verts),dim,init,np.median(np.array(diag),axis=0),sum(a[-1]for a in diag),flush=True)
    out=D/'vessel'/(s+'_'+u+'.ply')
    new=move((v.astype(float)*t['scale']-center)@U,init)@U.T+center
    write_mesh_ply(out,new/t['scale'],f,col)
    pp=out.with_suffix('.json');output(pp,poses)
    r.update(file=out.name,sha256=sha(out),posefile=pp.name,posehash=sha(pp),basis=U.tolist(),center=center.tolist(),dimension=dim.tolist(),delta=init.tolist(),diag=diag)
    return r
if __name__=='__main__':
    (D/'vessel').mkdir()
    with ProcessPoolExecutor(5)as pool:rows=list(pool.map(candidate,keys))
    lock('vessel',rows,__file__,inputs=sha(Q/'inputs.json'),helpers=sha(D/'planefit.py'))
