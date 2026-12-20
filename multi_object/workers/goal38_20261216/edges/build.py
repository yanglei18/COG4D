"""One prediction for each track. No evaluation inputs."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'shape'))
from inputs import *
import cv2
cv2.setNumThreads(1)
from cog4d.completion.edge_width import thin_surface,measure_end_face,refine_thickness
exclude=read(B/'goal26_20261215/shapes/registered.json','c84c0f5dd8a870bb993a20ac0a2101e169fc0e53d7716cf5292c2acf7c6cb84e')
def export(t):
    s,u=t['s'],t['u']
    r=dict(s=s,u=u,src=t['mesh'])
    v,f,c,pts=mesh(t)
    box=thin_surface(pts)
    if box is None:return r
    r['size']=box.size.tolist()
    skip=sorted({int(q['frame'])for b in exclude['rows']if(b['s'],b['u'])==(s,u)for q in b['models'].values()})
    assert skip
    r['skip']=skip
    cam=contour(t)
    ids,Rs,ts,n=obs(t)
    job=next(z for z in plans if z['scene']==s and z['uid']==u)
    root=B/job['root']
    frames=read(root/'inputs/sequence_manifest.json')['frames']
    measures={}; sources={}
    for j,R,T in zip(ids,Rs,ts,strict=True):
        i=int(j)
        if i in skip or 'u'+str(i)not in cam:continue
        meta=frames[i]
        assert meta['camera_id']=='cam1'
        image=cv2.imread(str(check(Path(meta['rgb_path']),meta['sha256'])))
        assert image.shape==(1080,1920,3)
        uv=cam['u'+str(i)].astype(float).reshape(-1,2)
        a=measure_end_face(image[:,:,::-1],uv,cam['K'],R@box.axes,R@box.center+T,box.size)
        sources[i]=meta['sha256']
        if a is not None:measures[i]=a
    assert not set(skip)&set(measures)
    r['rgb']=sources
    r['measure']={i:[a.ratio,a.side] for i,a in measures.items()}
    x=refine_thickness(v,box,measures)
    print(t['i'],s,len(measures),x is not None,flush=True)
    if x is None:return r
    train=[a.ratio for i,a in measures.items()if (i//10)%3!=1]
    held=np.array([a.ratio for i,a in measures.items()if (i//10)%3==1])
    factor=float(np.median(train))
    a=abs(held-1);b=abs(held-factor)
    r['fit']=dict(train=len(train),held=len(held),wins=int(np.sum(b<a)),ratio=factor,before=float(np.median(a)),after=float(np.median(b)))
    p=D/f"thickness{t['i']}.ply"
    assert not p.exists()
    write_mesh_ply(p,x,f,c)
    vv,ff,cc=read_ascii_mesh_ply(p)
    assert np.allclose(vv,x,atol=2e-6) and np.array_equal(f,ff) and np.array_equal(c,cc)
    def normals(verts):
        a,b,c=verts[f].astype(float).transpose(1,0,2)
        return np.cross(b-a,c-a)
    old=normals(v);new=normals(vv)
    good=np.linalg.norm(old,axis=1)>1.e-12
    dot=np.sum(old[good]*new[good],axis=1)/np.sum(old[good]**2,axis=1)
    assert dot.min()>0
    r.update(file=p.name,mesh=sha(p),orientation=float(dot.min()))
    print(t['i'],r['fit'],flush=True)
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:rows=list(pool.map(export,plan['rows']))
    save(D/'lock.json',dict(**header(__file__),poses=sha(Q/'combined.json'),package=sha(package),
        inputs=sha(W/'inputs.py'),rows=rows,contours=sha(H/'inputs.json'),cameras=sha(G/'lock.json')))
    print(sha(D/'lock.json'),time.ctime())
