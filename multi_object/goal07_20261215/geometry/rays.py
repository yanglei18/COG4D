"""Align foreground rays with the same fixed camera used for the fused G06 background."""
from source import *
from concurrent.futures import ProcessPoolExecutor
import cv2,platform,scipy
cv2.setNumThreads(1)
def fit(x):
    h,w=x.shape[:2]
    y,i=np.mgrid[:h:8,:w:8]
    pts=x[y,i].astype(float)
    rays=pts[:,:,:2]/pts[:,:,2:]
    uv=np.stack([(i+.5)/w,(y+.5)/h,np.ones_like(i)],axis=-1)
    a=uv.reshape(-1,3);b=rays.reshape(-1,2)
    ok=np.isfinite(b).all(axis=1)&(pts[:,:,2].ravel()>0)
    assert ok.mean()>.9
    for i in range(3):
        z=np.linalg.lstsq(a[ok],b[ok],rcond=None)[0]
        dist=np.linalg.norm(a@z-b,axis=1)
        ok=ok&(dist<=np.quantile(dist[ok],.95))
    K=np.column_stack([z,[0.,0.,1.]])
    return K,float(np.median(dist))
def task(s):
    aux=G/'geometry/independent'
    rec=read(aux/'lock.json')['scenes'][s]
    data=read(B/'round3/seven.json')['scenes'][s]
    assert data['signal']=='cam1'
    root=B/'round3/runs'/data['run']/'run'
    frames=read(checked(root/'geometry_manifest.json',data['geometry_manifest']))['frames']
    f=frames[0]['local_raw']
    raw=np.load(checked(root/f['path'],f['sha256']))
    single=np.load(checked(aux/(s+'.npz'),rec['hash']))['xyz']
    pred,err0=fit(raw)
    mono,err1=fit(cv2.resize(single,(raw.shape[1],raw.shape[0]),interpolation=cv2.INTER_NEAREST))
    assert max(err0,err1)<.015
    H=np.linalg.solve(pred,.5*(pred+mono))
    stats=dict(input=pred.tolist(),mono=mono.tolist(),median=[err0,err1],transform=H.tolist(),raw=f['sha256'],aux=rec['hash'],geometry=data['geometry_manifest'])
    rows=[]
    for u,t in scenes[s].items():
        # Correct the centroid independently of where the mesh vendor put its origin.
        center=cloud(s,u,t).mean(0)
        poses={}
        for i,pose in t['poses'].items():
            A=np.array(frames[int(i)]['t_world_from_camera'])
            r,c=camera_pose(t,pose,A)
            centroid=center@r.T+c
            translation=np.array(pose['translation'])+(centroid@H-centroid)@A[:3,:3].T
            poses[i]=dict(rotation=pose['rotation'],translation=translation.tolist())
        q=D/'rays'/(s+'_'+u+'.json')
        output(q,poses)
        rows.append(dict(s=s,u=u,mesh=t['mesh_sha256'],label=t['label'],posefile=q.name,posehash=sha(q)))
    print(s,np.diag(H)[:2],err0,err1,flush=True)
    return s,stats,rows
if __name__=='__main__':
    (D/'rays').mkdir()
    with ProcessPoolExecutor(6)as pool: res=list(pool.map(task,scenes))
    output(D/'rays/lock.json',dict(method='rays',bundle=sha(M/'bundle.json'),source=sha(D/'source.py'),script=sha(Path(__file__)),env=[platform.python_version(),np.__version__,scipy.__version__],seed=0,scenes={s:z for s,z,_ in res},rows=[r for _,_,rows in res for r in rows]))
