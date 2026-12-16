"""One prediction for each track. No evaluation inputs."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'shape'))
from inputs import *
from rounded import observations,estimate,deform
m=read(Q.parent/'shape/measurement.json','c95713711bbece3e63461b4e8a16a95c6712319912ebd6f4486ef2095a429d4a')
assert m['library']==sha(Q.parent/'shape/rim.py')
exclude=read(B/'goal26_20261215/shapes/registered.json','c84c0f5dd8a870bb993a20ac0a2101e169fc0e53d7716cf5292c2acf7c6cb84e')
def export(t):
    s,u=t['s'],t['u']
    r=dict(s=s,u=u,src=t['mesh'])
    v,f,c,pts=mesh(t)
    a=fit_vessel(pts)
    if a is None:return r
    skip=sorted({int(q['frame'])for b in exclude['rows']if(b['s'],b['u'])==(s,u)for q in b['models'].values()})
    assert skip and u in m['estimates']
    r['skip']=skip
    obs=observations(m['estimates'][u],skip)
    radius=a.diameter/2
    prior=a.height/radius
    z=estimate(obs,prior)
    if z is None:return r
    assert not set(skip)&set(z['train']+z['held'])
    ratio=z['height']/prior
    local=(v.astype(float)-a.center)@a.axes/radius
    x=deform(local,prior/2,ratio)@a.axes.T*radius+a.center
    p=D/f"rounded{t['i']}.ply"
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
    r.update(file=p.name,mesh=sha(p),orientation=float(dot.min()),prior=prior,ratio=ratio,fit=z)
    print(t['i'],r,flush=True)
    return r
if __name__=='__main__':
    rows=list(map(export,plan['rows']))
    save(D/'lock.json',dict(**header(__file__),poses=sha(Q/'combined.json'),decision=sha(Q.parent/'shape/measurement.json'),
        inputs=sha(W/'inputs.py'),rounded=sha(D/'rounded.py'),rows=rows))
    print(sha(D/'lock.json'),time.ctime())
