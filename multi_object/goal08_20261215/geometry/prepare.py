"""Freeze input silhouettes and dominant support plane at a fixed camera. No external depth or GT."""
from project import *
import scipy
def plane(s):
    entry=info[s]
    root=B/'round3/runs'/entry['run']/'run'
    assert entry['signal']=='cam1'
    g=read(checked(root/'geometry_manifest.json',entry['geometry_manifest']))['frames'][0]
    m=read(checked(root/'full_run_manifest.json',entry['manifest_hash']))
    def load(t):return checked(root/t['path'],t['sha256'])
    q=read(load(read(load(m['foundation_run_manifest']))['decomposition_manifest']))['frames'][0]
    ok=~np.load(load(q['background_exclusion']))
    zz=np.load(load(g['local_raw']));h,w=ok.shape
    y,x=np.indices((h,w))
    rng=np.random.default_rng(0)
    ok &= (y>h*.35)&(x>w*.09)&(x<w*.91)&np.isfinite(zz).all(-1)&(zz[:,:,2]>0)
    pts=zz[ok].astype(float)
    p=pts[rng.choice(len(pts),min(20000,len(pts)),replace=False)]
    a,b,c=p[rng.integers(0,len(p),size=(3,500))]
    n=np.cross(b-a,c-a); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
    bias=np.sum(n*a,axis=1)
    loss=np.abs(p[:3000]@n.T-bias); scale=np.median(p[:,2])
    good=(np.abs(n[:,1])>.33)&(np.abs(bias)>.12*scale)
    k=np.argmax(np.mean(loss<.01*scale,axis=0)*good)
    d=bias[k];n=n[k]
    for i in range(4):
        subset=p[abs(p@n-d)<(.02-i*.003)*scale]
        n=np.linalg.eigh(np.cov(subset.T))[1][:,0];d=np.median(subset@n)
    if d<0:n=-n;d=-d
    print(s,'table',n.round(3),round(d,4),round(len(subset)/len(p),2),flush=True)
    return dict(s=s,n=n.tolist(),offset=d,frac=len(subset)/len(p),manifest=entry['geometry_manifest'],mask=q['background_exclusion']['sha256'])
def job(key):
    s,u=key;t=scenes[s][u]
    root,obs,frames,K,load=setup(s,u)
    coords={}; hashes={}
    for q in obs:
        i=q['frame_index']
        if str(i)not in t['poses'] or not q.get('owned_mask'):continue
        m=load(q['owned_mask']);hashes[str(i)]=q['owned_mask']['sha256']
        if m.sum()<512:continue
        contours=cv2.findContours(m.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        cs=[v[:,0] for v in contours if cv2.contourArea(v)>max(m.sum()*.002,28)]
        if not cs:continue
        uv=np.vstack(cs)
        coords['u'+str(i)]=uv.astype('i2')
        coords['area'+str(i)]=m.sum()
        coords['T'+str(i)]=np.array(frames[i]['t_world_from_camera'])
    path=D/'samples'/(s+'_'+u+'.npz')
    np.savez_compressed(path,K=K,**coords)
    return dict(s=s,u=u,manifest=sha(root/'track_manifest.json'),hashes=hashes,file=path.name,sha256=sha(path))
if __name__=='__main__':
    (D/'samples').mkdir()
    with ProcessPoolExecutor(7)as pool:
        planes=list(pool.map(plane,scenes));rows=list(pool.map(job,keys))
    output(D/'samples/inputs.json',dict(src=sha(Path(__file__)),project=sha(D/'project.py'),source=sha(D/'source8.py'),rays=sha(G7/'geometry/rays/lock.json'),rows=rows,planes=planes,seed=0))
