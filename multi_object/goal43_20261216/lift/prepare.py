"""Frozen G42 camera-1 correspondences. Change the observed 3-D endpoint only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,hashlib,time
W=Path(__file__).resolve().parent
F=W.parents[1]/'goal36_20261216/fit'
assert __debug__ and hashlib.sha256((F/'shared.py').read_bytes()).hexdigest()=='b003d061e6c3e83fb33438044f20cf5d3e8936657c67d64196ec3c759c9d5899'
sys.path.insert(0,str(F))
from shared import *
last=B/'goal41_20261216'
new=B/'goal42_20261216'
pin=read(W/'inputs.json')
lp=read(B/'goal17_20261215/rebuild/preparation.json','02ef2a9a41af4bd3f3322cbeb88a0224b09df93d5720847f67e10e6651243f08')
lookup=np.load(check(B/'goal17_20261215/rebuild/idx.npy',lp['idx']))
lock=read(G/'lock.json','7c37b9033c9081fbc83710bbf158b9b11750766ac02b3911c8d57e451c14ca32')
def inputs(i):
    spec=pin[i]; p=new if i==10 else last
    f=read(p/'fit'/f'fresh{i}.json',spec['solve'])
    r=f['row']
    d=read(p/'direct'/f'pred_fresh{i}.json',spec['pred'])
    assert r['slot']==spec['i']==i and f['orig_cfg']==solved['configs']['original_joint'] and spec['solve']==d['source']
    assert r['s']==plans[i]['scene']==d['s'] and r['u']==plans[i]['uid']==d['u']
    root=B/r['folder']
    rep=read(root/'report.json',r['report'])
    assert rep['cache']==r['cache'] and rep['mesh']==r['mesh']==d['mesh'] and rep['seed']==0
    return r,d,root,rep
def scene(s):
    ids=[i for i,t in enumerate(plans)if t['scene']==s]
    t=lock['scenes'][s]
    with np.load(check(G/(s+'.npz'),t['hash']))as z:T,X=z['T'],z['X']
    with np.load(check(N/(s+'.npz'),t['input']))as z:
        local,world=z['xyz'],z['w']
        assert np.array_equal(z['T'],T)
    out=[]
    for i in ids:
        r,d,root,rep=inputs(i)
        f=B/plans[i]['root']
        meta=read(f/'geometry_manifest.json',rep['src'][0])['frames']
        with np.load(check(root/'cache.npz',r['cache']))as z:
            old=z['y']
            records=json.loads(z['metadata'].tobytes())
        newpts=np.empty_like(old)
        pixels=np.empty((len(old),2),dtype=np.int32)
        distances=[]
        pos=0;last_index=None
        for h in records:
            j=h['frame_index'];n=h['size']
            assert meta[j]['frame_id']==h['frame_id'] and h['track_uid']==r['u']
            folder=(root/h['render_request']['observation_image']['path']).parent
            assert folder.is_relative_to(root) and folder.name==('candidate_%03d'%h['candidate_index'])
            pix=np.load(folder/'observation_source_pixels.npy')
            assert pix.shape==(n,2) and np.array_equal(pix,np.rint(pix))
            ix=slice(pos,pos+n);pixels[ix]=pix
            u,v=pixels[ix].T
            assert min(u.min(),v.min())>=0
            idx=lookup[v,u]
            assert np.array_equal(old[ix],world[j].reshape(-1,3)[idx]),(i,j,n)
            if last_index!=j:
                a=meta[j]['local_raw']
                target=np.load(check(f/a['path'],a['sha256']),mmap_mode='r')
                assert np.array_equal(X[j],meta[j]['t_world_from_camera'])
                last_index=j
            y=target[v,u].astype(float)
            assert np.all(y[:,2]>0) and np.isfinite(y).all()
            z=local[j].reshape(-1,3)[idx].astype(float)
            assert np.all(z[:,2]>0)
            center=X[j,:3,3]; R=X[j,:3,:3]
            newpts[ix]=(y@R.T)*d['depth']+center
            distances.append(np.column_stack((y[:,2]/z[:,2], np.linalg.norm(y[:,:2]/y[:,2:]-z[:,:2]/z[:,2:],axis=1))))
            pos+=n
        assert pos==len(old)==r['pairs'] and len(records)==r['candidates']
        factor=d['depth']
        q=np.quantile(np.vstack(distances),[.1,.5,.9],axis=0)
        fn=W/f'points{i}.npz'
        with fn.open('xb')as stream:np.savez_compressed(stream,pixels=pixels,y=newpts)
        row=dict(i=i,s=s,u=r['u'],mesh=r['mesh'],cache=r['cache'],pairs=pos,n=r['valid'],k=len(records),
             scene_source=t['input'],poses=t['hash'],geometry=rep['src'][0],factor=factor,quantiles=q.tolist(),
             points=sha(fn),pixel_hash=hashlib.sha256(pixels.tobytes()).hexdigest())
        out.append(row)
        print(i,s,pos,round(factor,4),q[1].round(5).tolist(),flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(5)as pool:
        rows=[r for sub in pool.map(scene,sorted(lock['scenes']))for r in sub]
    rows.sort(key=lambda z:z['i'])
    assert [r['i']for r in rows]==list(range(16))
    dest=W/'lock.json'
    save(dest,dict(**header(__file__),inputs=sha(W/'inputs.json'),rows=rows))
    print('done',sum(r['pairs']for r in rows),sha(dest),flush=True)
