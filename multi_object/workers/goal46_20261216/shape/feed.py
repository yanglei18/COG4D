"""Read the source RGB stream, inferred masks and held prediction samples, never the evaluators."""
from pathlib import Path
import sys,hashlib,ctypes,cv2,time
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
script=here.parents[1]/'goal38_20261216/shape/inputs.py'
assert __debug__ and hashlib.sha256(script.read_bytes()).hexdigest()=='219103a7e61428000cbaf83a77391b56fc4247dfab3e7b70c42a67913943e79a'
sys.path.insert(0,str(script.parent))
from inputs import B,check,read,save,header,plans,src,G,H,lock,sha,package,np,read_ascii_mesh_ply,write_mesh_ply
from importlib.util import spec_from_file_location,module_from_spec
profile=check(B/'goal39_20261216/slab/profile.py','2e5f95efd959f5a33373abb5aa36ff004298805407dcd887ca5a340eb04c0271')
spec=spec_from_file_location('safe',profile)
safe=module_from_spec(spec);spec.loader.exec_module(safe)
cv2.setNumThreads(1)
F=B/'goal43_20261216'
pins=read(F/'lift/inputs.json','8c0c80dd6d9a05cd0deb7753d6ec0806dcb4bfe1bc9c6578c66b26547f860d8e')
states=read(F/'path/post.json','0b357209253830ce43355ab2b50ac9635a3f332f7b682172dba2691417bcd144')
raw=B/'goal26_20261215/shapes/registered.json'
exclude=read(raw,'c84c0f5dd8a870bb993a20ac0a2101e169fc0e53d7716cf5292c2acf7c6cb84e')
cpp=check(B/'goal44_20261216/synthetic/render.cpp','4ef81bdfb6e8b675416f764b0794040584e72a4ccc5b4a99f986938868ad0348')
draw=ctypes.CDLL(str(here/'draw.so')).draw
draw.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
draw.restype=None
def render(v,faces,R,t,Kinv):
    camera=v@R.T+t
    if np.min(camera[:,2])<1e-4:return None
    h=camera@Kinv
    uv=h[:,:2]/h[:,2:]*[1920,1080]-.5
    m=np.ascontiguousarray(np.c_[uv,1/camera[:,2]],dtype=np.float64)
    assert np.isfinite(m).all() and faces.dtype==np.int32 and faces.flags.c_contiguous
    z=np.zeros((1080,1920),dtype=np.float64)
    draw(m.ctypes.data,faces.ctypes.data,len(faces),z.ctypes.data)
    np.divide(1.,z,out=z,where=z>0)
    return z
class Source:
    def __init__(self,i):
        self.i=i
        o=pins[i]
        h=B/('goal42_20261216' if i==10 else 'goal41_20261216')
        d=read(h/'direct'/f'pred_fresh{i}.json',o['pred'])
        s,u=d['s'],d['u']
        self.s,self.u=s,u
        a=plans[i]
        assert (s,u,i)==(a['scene'],a['uid'],d['slot']) and d['source']==o['solve']
        post=read(F/'path'/f'post_{s}.json',states['files'][s])
        q=next(y for y in post['rows']if y['u']==u)
        assert q['mesh']==d['mesh']
        self.v,f,self.col=read_ascii_mesh_ply(check(B/d['path'],d['mesh']))
        self.v=self.v.astype(float)
        self.f=np.ascontiguousarray(f,dtype='i4')
        assert self.f.min()>=0 and self.f.max()<len(self.v) and self.f.shape[1]==3
        self.scale,={t['scale']for t in q['poses'].values()}
        with np.load(check(G/(s+'.npz'),lock['scenes'][s]['hash']))as z:self.X=z['X'].astype(float)
        entry=next(w for w in src['rows']if (w['s'],w['u'])==(s,u))
        with np.load(check(H/entry['file'],entry['sha256']))as z:self.K=z['K'].astype(float)
        self.J=np.linalg.inv(self.K)
        self.skip={int(w['frame'])for m in exclude['rows']if(m['s'],m['u'])==(s,u)for w in m['models'].values()}
        self.skip.add(int(a['preferred']))
        self.root=B/a['root']
        track=next(y for y in read(self.root/'track_manifest.json',a['tracks_sha'])['tracks']if y['track_uid']==u)
        self.masks={m['frame_index']:m['owned_mask']for m in track['observations']if m['owned_mask']}
        self.poses={int(k):p for k,p in q['poses'].items()}
        self.depth=d['depth']
        self.samples=check(h/'fit'/f'points_fresh{i}.npz',d['points'])
        self.ids=sorted(self.poses.keys()-self.skip)
        self.details=dict(i=i,s=s,u=u,src=d['mesh'],path=d['path'],pred=o['pred'],poses=states['files'][s],
            mask=a['tracks_sha'],cam=lock['scenes'][s]['hash'],intr=entry['sha256'],points=d['points'],
            depth=d['depth'],skip=sorted(self.skip),n=len(q['poses']))
    def frames(self,keys):
        with np.load(self.samples)as z:
            for j in keys:
                mask=self.masks[j]
                m=np.load(check(self.root/mask['path'],mask['sha256'])).astype('u1')
                assert m.shape==(1080,1920)
                X=self.X[j];p=self.poses[j]
                R=X[:3,:3].T@np.array(p['rotation'])
                t=X[:3,:3].T@(np.array(p['translation'])-X[:3,3])/self.scale
                obs=z[str(j)][:,3:].astype(float)*self.depth/self.scale
                yield j,m,obs,R,t
if __name__=='__main__':
    def probe(i):
        a=Source(i)
        if not a.ids:return (i,'skipped')
        j,m,obs,R,t=next(a.frames([a.ids[len(a.ids)//2]]))
        z=render(a.v,a.f,R,t,a.J)
        hh=obs@a.J
        x,y=np.rint(hh[:,:2]/hh[:,2:]*[1920,1080]-.5).astype(int).T
        good=(x>=0)&(y>=0)&(x<1920)&(y<1080)
        y,x=y[good],x[good]
        pred=z[y,x]
        ok=pred>0
        return i,a.s,len(a.f),j,round((m&(z>0)).sum()/(m|(z>0)).sum(),3),round(m[y,x].mean(),3),round(ok.mean(),3),np.round(np.percentile((obs[good,2]-pred)[ok],[10,50,90]),3).tolist() if ok.any() else None
    with ProcessPoolExecutor(8) as pool:
        for t in pool.map(probe,range(16)):print(t)
