"""Measure the short side between two parallel RGB edges on a thin rigid object, cam1 only."""
from inputs import *
from inputs import _orient
import cv2
cv2.setNumThreads(1)
Q=B/'goal08_20261215/geometry/samples'
contours=load(Q/'inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d')
series=load(B/'round3/seven.json','229226e4c8204ddd68062c164c467b8fae795a931ebfb65821f59918236a5cba')['scenes']
def edge_profile(job):
    r,t,i,W,C,K,uv,photo=job
    width=np.array(t['d'])
    side=np.sign(-W.T@C)
    # Physical front edge at the outer corner closest to the input camera along the long axis.
    p=C+side[0]*.5*width[0]*W[:,0]-side[2]*.5*width[2]*W[:,2]
    span=width[1]*W[:,1]
    normal=side[2]*W[:,2]
    inv=np.linalg.inv(K)
    def project(x):
        v=x@inv
        return v[...,:2]/v[...,2:]*[1920,1080]-.5
    result=dict(i=i,src=photo['sha256'])
    if min(abs((W.T@C)[[0,2]]))/np.linalg.norm(C)<.33:return result
    q=project(np.stack([p,p+span,p+width[2]*normal]))
    tangent=q[1]-q[0];e=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
    if np.dot(e,q[2]-q[0])<0:e=-e
    height=(q[2]-q[0])@e
    if height<7:return result
    centers=p+np.linspace(-.36,.36,60)[:,None]*span
    base=project(centers)
    # Find the adjacent owned contour in each strip. Reject fragmented or curved silhouettes.
    dist=uv[None]-base[:,None]
    along=dist@(tangent/np.linalg.norm(tangent))
    up=dist@e
    nearby=(abs(along)<1.7)&(abs(up)<height)
    boundary=np.where(nearby,up,np.inf).min(1)
    ok=np.isfinite(boundary)
    if ok.sum()<32:return result
    x=np.linspace(-1,1,len(base))
    for _ in range(4):
        if ok.sum()<32:return result
        poly=np.polyfit(x[ok],boundary[ok],1)
        shift=np.polyval(poly,x)
        ok=np.isfinite(boundary)&(abs(boundary-shift)<max(.22*height,3))
    if ok.sum()<32:return result
    path=checked(Path(photo['rgb_path']),photo['sha256'])
    assert photo['camera_id']=='cam1'
    img=cv2.imread(str(path))
    assert img.shape==(1080,1920,3)
    # Project samples at offsets along the predicted normal instead of assuming a constant pixels/mm ratio.
    uvp=project(centers[None]+normal[None,None]*width[2]*np.arange(-20,91)[:,None,None]/50)
    uvp+=shift[None,:,None]*e[None,None,:]
    pixels=cv2.remap(img,uvp.astype('f4'),None,cv2.INTER_LINEAR).astype(float)
    # A two-pixel gradient suppresses small texture. Take the median across parallel strips.
    k=max(1,round(50./height))
    edge=np.zeros(pixels.shape[:2])
    edge[k:-k]=np.linalg.norm(pixels[2*k:]-pixels[:-2*k],axis=2)
    profile=np.median(edge[:,ok],axis=1)
    bottom=10+np.argmax(profile[10:31])
    lo=bottom+16; hi=min(bottom+78,len(profile)-k)
    top=lo+np.argmax(profile[lo:hi])
    strength=float(min(profile[bottom],profile[top]))
    visible=(np.argmax(edge[lo:hi,ok],axis=0)+lo)
    agree=float(np.mean(abs(visible-top)<=max(k,3)))
    # Subpixel interpolation by using a gradient-weighted centroid locally.
    def peak(idx):
        w=np.arange(idx-k,idx+k+1)
        return np.average(w,weights=profile[w]+1.e-9)
    ratio=float((peak(top)-peak(bottom))/50)
    result.update(width=width[2],height=height,front=float(side[2]),q0=shift.mean(),ratio=ratio,edge_strength=strength,consensus=agree,visible=int(ok.sum()),top=int(top),bottom=int(bottom),profile=profile.tolist(),valid=bool(strength>24 and agree>.5 and .35<ratio<1.5))
    return result
if __name__=='__main__':
    plan=load(D/'geometry.json','47ab0b1ee5967a8ba0ec5e6eec61c72484330b6d024f8ea646918bc00c105e36')
    assert plan['source']==sha(src)and plan['script']==sha(D/'inputs.py')
    rows=[]
    for r,t in zip(frozen['rows'],plan['rows'],strict=True):
        t['d']=t['size'];d=t['d']
        if t['n']<24 or not (d[2]<.30*d[1]and d[1]>.55*d[0]and t['median']<.14):continue
        s,u=r['s'],r['u']
        v,f,col,X=points(r)
        U,c,d=_orient(X)
        assert np.allclose(d,t['d'])
        scene=series[s]
        root=B/'round3/runs'/scene['run']/'run'
        imgs=load(root/'inputs/sequence_manifest.json',scene['sequence_sha'])['frames']
        record=next(q for q in contours['rows']if(q['s'],q['u'])==(s,u))
        jobs=[]
        with np.load(checked(Q/record['file'],record['sha256']))as cam:
            for i,W,C,y in frames(r,U,c,1.):
                if 'u'+str(i)not in cam:continue
                jobs.append((None,t,i,W,C,cam['K'],cam['u'+str(i)],imgs[i]))
        with ProcessPoolExecutor(8)as pool:res=list(pool.map(edge_profile,jobs,chunksize=2))
        print(s,len(res),sum('ratio'in a for a in res),flush=True)
        for label in ['train','held']:
            part=[a for a in res if a.get('valid')and ((a['i']//10)%3==1)==(label=='held')]
            print(s,label,len(part),np.round(np.quantile([a['ratio']for a in part],[.1,.5,.9]),4) if part else None,flush=True)
        rows.append(dict(s=s,u=u,mesh=r['hash'],contours=record['sha256'],sequence=scene['sequence_sha'],frames=res))
    write(D/'edge.json',dict(formal=False,source=sha(src),code=sha(Path(__file__)),geometry=sha(D/'geometry.json'),kernel=sha(D/'inputs.py'),wheel=sha(wheel),seed=0,version=[platform.python_version(),np.__version__,cv2.__version__],rows=rows))
