"""Diagnostic only. G48 fixed_R/A, unchanged SG. No metric-driven selection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
D=here.parents[1]/'goal48_20261216/candidate'
assert __debug__ and hashlib.sha256((D/'score.py').read_bytes()).hexdigest()=='0651bda7d7fe08b46d65eb6b065a95246e8bb1b8c9507a9e5ff0e9c3dda26d09'
from importlib.util import module_from_spec,spec_from_file_location
spec=spec_from_file_location('candidate48',D/'score.py')
candidate=module_from_spec(spec)
sys.modules['candidate48']=candidate
spec.loader.exec_module(candidate)
from candidate48 import read,sha,g,fast,p,surfaces,poses,scene,save,refpoints,original,lookup,co,index,meshes,transforms
G=read(D/'scores.json','72f4aac727cc7beeacf182df112d3127b2bb1f841cf41319f68c2339daef7f0b')
assert G['script']==sha(D/'score.py') and G['plan']==sha(D/'lock.json')
assert G['refs']==co.pins and G['protocol']==p.to_dict() and G['kernel']==sha(Path(fast.__file__))
expect={(r['s'],r['u'],r['oid'],r['i']):r['scores'] for r in G['rows'] if r['ref']=='A'}
keys=sorted(k for k,b in original if b=='A')
assert len(keys)==len(expect)==1939 and p.random_seed==0

import json,cv2,ctypes
from zbuffer_visibility import zbuffer_support
cv2.setNumThreads(1)
from candidate48 import B,check
base=here.parent
R=B/'goal05_20261215/reference'; M=B/'goal23_20261215/MaskExport/masks'
sensor=Path('/opt/multi_object')
rig=read(base/'rig/rig.json','ffd91de2fe4f7354d2733bb516f6ad1e61642c4b5b55a0855ec3508dc946acb2')['scenes']
mask=read(M/'index.json','73347728bdb293afcb47757bebf717f29bbb31846efc33535f965afce5272ccc')
obs={(z['scene'],z['frame'],z['oid']):z for z in mask['observations']}
ref=base/'reference'
hfile=ref/'hybrid.json'
rec=read(hfile,'caca59f00b84645298390b9e1d513bd861d10293a7e69918ffca9dc68b82f4e0')['rows']
fr={s:json.loads((R/'replay'/(s+'.json')).read_bytes())['frames'] for s in rig}
raster=B/'goal46_20261216/shape/draw.so'
draw=ctypes.CDLL(str(check(raster,raster.with_suffix(".sha256").read_text().strip()))).draw
draw.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
draw.restype=None
mesh={}
for su,a in index.items():
    fit=a['variants'].get(a['choice'])
    f=check(D/fit['file'],fit['mesh'])if fit else check(B/a['path'],a['src'])
    v,h,_=co.read_ascii_mesh_ply(f)
    assert h.max()<len(v) and h.min()>=0
    mesh[su]=(v,np.ascontiguousarray(h,dtype='i4'))
def z_test(vertices,tri,x,cams,label,depth):
    cols=[]
    for i,(tr,f) in enumerate(cams):
        def project(a):
            z=a@tr[:3,:3].T+tr[:3,3]
            assert np.min(z[:,2])>0 and np.isfinite(z).all()
            return z[:,:2]/z[:,2:]*f+[959.5,539.5],z[:,2]
        uv,z=project(vertices)
        buf=np.zeros((1080,1920),dtype='f8')
        m=np.ascontiguousarray(np.c_[uv,1/z],dtype='f8')
        draw(m.ctypes.data,tri.ctypes.data,len(tri),buf.ctypes.data)
        pts,sample=project(x)
        u,v=np.rint(pts).astype(int).T
        hit=(u>=0)&(u<1920)&(v>=0)&(v<1080)
        u=u.clip(0,1919);v=v.clip(0,1079)
        inv=buf[v,u]
        mz=np.divide(1.,inv,out=np.zeros(len(x)),where=inv>0)
        owner,d=depth[i]
        who=owner[v,u]
        oz=np.where((who>0)&(who!=label),d[v,u]*.001,0.)
        cols.append((hit,sample,mz,oz))
    args=[np.stack(arr)for arr in zip(*cols)]
    a,b=zbuffer_support(*args)
    assert np.all(~b|a)
    return a,b,args[0].any(axis=0)
def frame(row):
    s,i,j=row['s'],row['i'],row['j']
    f=f'{i:05d}'
    cfg=rig[s]['same_object']
    if refname=='A':
        info=fr[s][i]
        assert i==info['i']
        file=R/f'run{6+j%4}'/s/(f+'.npz')
        meta=json.loads(file.with_suffix('.json').read_bytes())
        with np.load(check(file,info['source']))as z:
            T=np.asarray(info['poses'])@z['poses']
            T[:,:3,3]*=meta['scale01']
        assert np.max(abs(T[1]-np.eye(4)))<1e-4
    else:
        P=np.array(cfg['poses']);T=np.linalg.inv(P[1])@P
        with np.load(check(ref/'hybrid'/f'{j:03d}.npz',row['sha']))as z:
            ys={o:z[o]for o in row['oid']}
    T[1]=np.eye(4)
    cams=list(zip(np.linalg.inv(T),cfg['f']))
    depth=[];ids=row['oid']
    for c in range(4):
        owner=np.zeros((1080,1920),dtype='u1')
        stable=owner
        if len(ids)>1:
            file=sensor/s/'unpacked'/f'unpack_cam_{c}_sync'/'depth'/(f+'.png')
            dd=cv2.imread(str(check(file,row['depths'][c])),-1)
            assert dd.shape==owner.shape and dd.dtype==np.uint16
            kernel=np.ones((5,5),'u1')
            valid=(dd>200)&(dd<2500)&((cv2.dilate(dd,kernel)-cv2.erode(dd,kernel))<30)
            stable=np.where(valid,dd,0)
            for label,o in enumerate(ids,1):
                mo=obs[s,i,o]['views'][c]
                if not mo['pixels']:continue
                q=cv2.imread(str(check(M/mo['path'],mo['sha256'])),0)>0
                assert q.sum()==mo['pixels'] and not owner[q].any()
                owner[cv2.erode(q.astype('u1'),kernel)>0]=label
        depth.append((owner,stable))
    out=[]
    for label,o in enumerate(ids,1):
        r=states[s,i,o]; u=r['u'];su=s,u
        key=s,u,o,f
        y=refpoints(key,'A',f'{s}_cam1_all:{o}:{f}') if refname=='A' else ys[o]
        q=dict(poses[su][f],translation=lookup[su]['uniform'][f])
        arm=index[su]['choice']
        points=surfaces[su]
        if arm=='fixed_R':
            points=meshes[su][arm]
            q.update(index[su]['variants'][arm]['poses'][f])
        vv,ff=mesh[su]
        vs=scene(vv,q);x=scene(points,q)
        a=dict(s=s,u=u,oid=o,i=i,n=len(x),views=sum(m['pixels']>0 for m in obs[s,i,o]['views']))
        for tag in ('base','strong'):
            w=r[tag]
            def aligned(pts):return w['scale']*(pts@np.asarray(w['R']).T)+w['t']
            xx=aligned(x)
            def metric(pts):
                return fast.surface_metrics(pts,y,p.oa_threshold_m,p.nn_chunk_size).to_dict() if len(pts) else dict(precision=0.,recall=0.,fscore=0.)
            full=metric(xx)
            assert all(w[k]==v for k,v in full.items())
            selfvis,vis,seen=z_test(aligned(vs),ff,xx,cams,label,depth)
            z=metric(xx[vis])
            own=metric(xx[selfvis]) if np.any(selfvis!=vis) else z
            assert z['recall']<=own['recall']<=full['recall']
            a[tag]=dict(full=full,self=own,visible=z,n_in=int(seen.sum()),n_self=int(selfvis.sum()),n_visible=int(vis.sum()))
        out.append(a)
    return out
if __name__=='__main__':
    for refname,dirname,log in [('A','align','align'),('W','test','score')]:
        fold=base/dirname
        while not (fold/(log+'.status')).exists():
            if (fold/'align.json').is_file() and len((fold/(log+'.log')).read_text().split()[-1])==64:break
            time.sleep(5)
        path=fold/'align.json'
        data=read(path,(fold/(log+'.log')).read_text().split()[-1])
        assert data['ref']==refname and data['baseline']==sha(D/'scores.json')
        states={(r['s'],r['i'],r['oid']):r for r in data['rows']}
        assert len(states)==1939 and set(states)==set(obs)
        start=time.monotonic();rows=[]
        with ProcessPoolExecutor(15)as pool:
            for j,group in enumerate(pool.map(frame,rec),1):
                rows.extend(group)
                if j%100==0 or j in (1,991):print(refname,j,round(time.monotonic()-start,2))
        assert len(rows)==1939
        dest=here/(refname+'.json')
        save(dest,dict(script=sha(Path(__file__)),helper=sha(here/'zbuffer_visibility.py'),raster=sha(raster),ref=refname,
                       anchors=sha(path),rig=sha(base/'rig/rig.json'),support=sha(hfile),masks=sha(M/'index.json'),
                       formal=False,protocol=p.to_dict(),rows=rows))
        print(refname,sha(dest))
