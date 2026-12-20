"""Second pass. Estimate handle height and reach from aperture and silhouette rays.
No auxiliary imagery, calibrated depth, evaluation labels or metrics."""
from pathlib import Path
import sys,time
D=Path(__file__).resolve().parent
G=D.parent/'shape'
sys.path.insert(0,str(G))
from measure import *
D=Path(__file__).resolve().parent
from feed import Source,render
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from field import stats
frame=read(D/'frame.json','672565cc9a610879ade9bf7b0d67ddd2562a20b4db9ed4513bc54e3da85b8341')
meta=read(B/'goal42_20261216/vessel/manifest.json','dca1bc4bed70a6efd69532bcffd6380e747a555caa4a1401e1f1a738fc9005be')
meas=read(B/'goal37_20261216/shape/measurement.json','c95713711bbece3e63461b4e8a16a95c6712319912ebd6f4486ef2095a429d4a')
uniform=read(L.parent/'temporal/simple.json',lock['simple'])
control=read(G/'lock.json','a7e850850066aee89703c087905f6a4b8950f82b82ceb16c8c3c21a8613717e7')
H0=meta['tip_elevation']
L0=meta['tip_radius_target']
def project(e,rays,z):
    n=np.array(e['normal'])
    c=np.array(e['center'])/e['radius']
    delta=rays*((c@n+z)/(rays@n))[:,None]-c-z*n
    rr=np.linalg.norm(delta,axis=1)
    return np.percentile(rr,99.7),np.median(delta[rr>=np.percentile(rr,99)],axis=0)
def fit(points,train,test):
    def error(p,indices):
        return np.array([project(*points[i],p[0])[0]-p[1]for i in indices])
    start=np.array([H0,L0])
    opt=least_squares(lambda p:error(p,train),start,loss='soft_l1',f_scale=.015,bounds=([-.2,.8*L0],[.4,1.2*L0]))
    assert opt.success and not set(train)&set(test)
    r=dict(train=train,held=test,old=start.tolist(),new=opt.x.tolist())
    for key,indices in [('train',train),('held',test)]:
        old,new=abs(error(start,indices)),abs(error(opt.x,indices))
        r[key+'_error']=[np.median(old),np.median(new),np.mean(old),np.mean(new),float(np.mean(new<old))]
    print('tip',r['old'],r['new'],r['train_error'],r['held_error'])
    return r
def update(a):
    i=a['i']
    rec=dict(i=i,s=a['s'],u=a['u'],src=a['src'],path=a['path'],choice='uniform',variants={})
    if a['src']!=frame['mesh']:return rec
    src=Source(i);u=src.u
    assert src.details['src']==a['src']==meta['sha256'] and u==meta['track']
    point=check(B/'goal08_20261215/geometry/samples'/f'{src.s}_{u}.npz','64a6102c748a7a8f2da17113d3789ce72ec08d445992a599447cf88ae585b046')
    gp={}
    with np.load(point) as mask:
        K=mask['K']
        for row in meas['estimates'][u]:
            j=row['i'];e=row['estimate']
            if not e:continue
            uv=mask[f'u{j}']
            rays=np.c_[(uv+.5)/[1920,1080],np.ones(len(uv))]@K
            assert abs(project(e,rays,0)[0]-e['reach'])<1e-5
            gp[j]=e,rays
    result=fit(gp,meta['train'],meta['held'])
    rec['fit']=result
    H,T=result['new']
    radius=frame['radius'];U=np.array(frame['basis']);center=np.array(frame['center'])
    assert np.linalg.det(U)>.9999
    q=(src.v-center)@U/radius
    rr=np.linalg.norm(q[:,:2],axis=1)
    tip=np.median(q[rr>rr.max()-.03],0)
    assert abs(tip[2]-H0)<1e-5 and abs(rr.max()-L0)<.0001
    t=((-q[:,0]-1.24)/(rr.max()-1.44)).clip(0,1)
    w=q+(t*t*(3-2*t))[:,None]*np.array([L0-T,0,H-H0])
    mv=src.v+((w-q)*radius)@U.T
    path=D/'handle.ply'
    assert not path.exists()
    write_mesh_ply(path,mv,src.f,src.col)
    v,f,c=read_ascii_mesh_ply(path)
    assert np.allclose(v,mv,atol=2.e-6) and np.array_equal(f,src.f) and np.array_equal(c,src.col)
    def norm(v):
        x,y,z=v.astype(float)[f].transpose(1,0,2)
        return np.cross(y-x,z-x)
    orig=norm(src.v)
    orient=np.min((norm(v)*orig).sum(1)/(orig**2).sum(1))
    assert orient>.5
    rec['mesh_edit']=dict(changed=int((t>0).sum()),vertices=len(t),min_area=orient,sha=sha(path))
    pose=uniform['rows'][i]['translations']
    for k,t0 in pose.items():src.poses[int(k)]['translation']=t0
    poses={}
    rec['support']={}
    # At measured times use the 3D rim normal, grip orientation and shared physical radius.
    # Only accept proposals that improve mask agreement. Preserve time support and scale.
    for j,m,obs,R,t0 in src.frames(sorted(gp.keys()&src.poses.keys())):
        e,ray=gp[j]
        length,grip=project(e,ray,H)
        if abs(length/T-1)>.1:continue
        n=np.asarray(e['normal']);d=-(grip-n*(grip@n));d/=np.linalg.norm(d)
        axes=np.column_stack([d,np.cross(n,d),n])
        theta=np.arctan2(tip[1],-tip[0])
        R1=axes@Rotation.from_rotvec([0,0,theta]).as_matrix()@U.T
        t1=np.asarray(e['center'])/e['radius']*radius-R1@center
        assert np.allclose(R1.T@R1,np.eye(3)) and np.linalg.det(R1)>.99999
        def score(Q,t):
            z=render(v,src.f,Q,t,src.J)
            return float(np.sum((z>0)&(m>0))/np.sum((z>0)|(m>0)))
        old,now=score(R,t0),score(R1,t1)
        rec['support'][j]=[old,now,Rotation.from_matrix(R1@R.T).magnitude(),np.linalg.norm(t1+R1@center-t0-R@center)/radius]
        if now<=old+.002:continue
        X=src.X[j]
        poses[f'{j:05d}']=dict(rotation=(X[:3,:3]@R1).tolist(),translation=(X[:3,:3]@t1*src.scale+X[:3,3]).tolist())
    print('accepted',len(poses),'of',len(rec['support']),'shape',rec['mesh_edit'])
    spec=dict(file=path.name,mesh=sha(path))
    rec['variants']={'tip':spec,'rim':dict(file=str(B/a['path']),mesh=a['src'],poses=poses),'joint':dict(**spec,poses=poses)}
    rec['choice']='joint' if result['held_error'][1]<result['held_error'][0] and result['held_error'][3]<result['held_error'][2] else 'rim'
    return rec
if __name__=='__main__':
    rows=[update(a)for a in anchor['rows']]
    assert sum(bool(r['variants'])for r in rows)==1
    path=D/'lock.json'
    save(path,dict(**header(__file__),anchor=lock['anchor'],simple=lock['simple'],rows=rows))
    print(sha(path))
