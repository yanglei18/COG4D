from pathlib import Path
import sys,json,hashlib
import numpy as np
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
from cog4d.grounding.contact_refinement import fit_vessel
D=Path(__file__).resolve().parent
R=D.parents[1]/'cog4d_goal38_20261216/round'
S=D.parents[1]/'cog4d_goal37_20261216/shape'
sys.path.insert(0,str(R))
from rounded import estimate, observations
lock=json.loads((R/'lock.json').read_text())['rows'][10]
file=D/'registered10.ply'
assert hashlib.sha256(file.read_bytes()).hexdigest()==lock['src']
v,f,c=read_ascii_mesh_ply(file)
a=fit_vessel(sample_mesh_surface(v,f,65536,stable_seed(0,lock['u'])))
rad=a.diameter/2
x=(v-a.center)@a.axes/rad
x[:,2]=a.height/(2*rad)-x[:,2]
meas=json.loads((S/'measurement.json').read_text())['estimates'][lock['u']]
obs=observations(meas,lock['skip'])
fit=estimate(obs,lock['prior'])
assert np.isclose(fit['height'],lock['fit']['height'])

def hits(x,axis,uv):
    p=x[f][:,:,[i for i in range(3) if i!=axis]+[axis]]
    a,b,d=p.transpose(1,0,2)
    e=b-a;g=d-a
    cross=lambda t,u:t[...,0]*u[...,1]-t[...,1]*u[...,0]
    det=cross(e,g)
    lo=p.min(1);hi=p.max(1)
    out=[]
    for u in np.unique(uv[:,0]):
        ii=np.where((lo[:,0]<=u)&(hi[:,0]>=u)&(abs(det)>1e-12))[0]
        for w in uv[uv[:,0]==u,1]:
            j=ii[(lo[ii,1]<=w)&(hi[ii,1]>=w)]
            q=np.array([u,w])-a[j,:2]
            s=cross(q,g[j])/det[j];t=cross(e[j],q)/det[j]
            z=a[j,2]+s*e[j,2]+t*g[j,2]
            out.append(np.unique(z[(s>=0)&(t>=0)&(s+t<=1)].round(7)))
    return out
if __name__=='__main__':
    print(a,rad,x.min(0),x.max(0))
    for axis in [2,0,1]:
        r=np.arange(-1.05,1.051,.05) if axis==2 else np.arange(0,.61,.025)
        for t,z in zip(r,hits(x,axis,np.c_[np.full_like(r,.011),r])):
            print(axis,round(t,3),z.round(4))
    print(np.quantile([e['estimate']['radius'] for e in meas if e['estimate']],[.1,.5,.9]))
