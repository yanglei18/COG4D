"""Circularize the body directly in the G37 frame without replacing the handle."""
from pan import *
from scipy.optimize import least_squares

def smooth(t):
    p=t.clip(0,1)
    return p*p*(3-2*p)

def harmonics(q,n=3):
    t=np.arctan2(q[:,1],q[:,0])[:,None]*np.arange(1,n+1)
    return np.c_[np.ones(len(q)),np.cos(t),np.sin(t)]

def robust(A,b):
    return least_squares(lambda u:A@u-b,np.linalg.lstsq(A,b,rcond=None)[0],
                         loss='soft_l1',f_scale=.003).x

def rim(q):
    r=np.linalg.norm(q[:,:2],axis=1)
    ang=np.arctan2(q[:,1],q[:,0])
    ids=[]
    for t in np.radians(np.arange(-152,153,4)):
        j=np.where((abs(t-ang)<np.radians(2))&(r>.8)&(r<1.09))[0]
        ids.append(j[q[j,2].argmin()])
    return q[ids]

def section(q,z):
    p=q[f]
    i,j=np.where((p[:,:,2]<z)&(np.roll(p[:,:,2],-1,axis=1)>=z))
    a,b=p[i,j],p[i,(j+1)%3]
    cross=a+(b-a)*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]
    theta=np.arctan2(cross[:,1],cross[:,0])
    radius=np.linalg.norm(cross[:,:2],axis=1)
    return np.array([cross[k[radius[k].argmax()]] for t in np.radians(np.arange(-176,180,4))
                     if len(k:=np.where((abs(theta-t)<np.radians(2))&(radius<1.08))[0])])

def warp(x):
    wall=section(x,.18)
    center=least_squares(lambda u:np.linalg.norm(wall[:,:2]-u[:2],axis=1)-u[2],
                         [0,0,1],loss='soft_l1',f_scale=.02).x[:2]
    q=x.copy()
    q[:,:2]-=center
    lip=rim(q)
    h=robust(harmonics(lip,2),lip[:,2])
    z=q[:,2]
    r=np.linalg.norm(q[:,:2],axis=1)
    taper=smooth((1.40-r)/.34)*smooth(r/.78)
    z-=(harmonics(q,2)[:,1:]@h[1:])*taper*smooth((.55-z)/.45)
    layers=[h[0]+.025,.18,.36,.46]
    offsets=[]
    for d in layers:
        pts=section(q,d)
        pts=pts[(pts[:,0]>-.85)|(abs(pts[:,1])>.40)]
        coef=robust(harmonics(pts),np.linalg.norm(pts[:,:2],axis=1))
        offsets.append(harmonics(q)@coef)
    target=np.median(np.linalg.norm(section(q,layers[0])[:,:2],axis=1))
    side=np.median([m['estimate']['radius'] for m in meas if m['i'] in fit['train']])
    print('train side/rim',side,'target rim',target)
    # Preserve the lower curvature relative to the straight portion of the wall.
    base=[np.median(np.linalg.norm(section(q,d)[:,:2],axis=1)) for d in layers]
    for j in range(1,len(layers)):
        offsets[j]-=target*(side-1)+min(0,base[j]-base[1])
    offset=offsets[0].copy()
    for j,(lo,hi) in enumerate(zip(layers,layers[1:])):
        offset+=smooth((z-lo)/(hi-lo))*(offsets[j+1]-offsets[j])
    q[:,:2]*=(1+taper*(target-offset)/np.maximum(r,.001))[:,None]
    q[:,:2]+=center
    return q,center

def check(q,center):
    y=q.copy()
    y[:,:2]-=center
    lip=rim(y)
    print('rim z p5/50/95',np.percentile(lip[:,2],[5,50,95]))
    for z in [.10,.15,.25,.32,.4]:
        p=section(y,z)
        p=p[(p[:,0]>-.85)|(abs(p[:,1])>.4)]
        print(z,'r p5/50/95',np.percentile(np.linalg.norm(p[:,:2],axis=1),[5,50,95]))
    for axis in [0,1,2]:
        steps=np.linspace(.13,.35,25) if axis!=2 else np.linspace(-.68,.68,97)
        vals=hits(y,axis,np.c_[np.full_like(steps,.011),steps])
        assert all(len(v)==(4 if axis!=2 else 2) for v in vals)
        print(axis,'thickness p5/50/95',np.percentile(np.diff(vals)[:,::2],[5,50,95]))
    return y

y,center=warp(x)
print('center',center)
old=check(x,center)
new=check(y,center)
z=np.load(R.parent/'shape/sample10.npz')
def side_error(q):
    # In-plane support opposite the handle, using the cam1 pose azimuth.
    lip=rim(q)
    ref=np.median(np.linalg.norm(section(q,np.median(lip[:,2])+.025)[:,:2],axis=1))
    errors=[]
    for m in meas:
        if m['i'] not in fit['held']:continue
        e=m['estimate']
        rotation=z['R'][z['i']==m['i']][0]@a.axes
        side=(np.cross(e['normal'],e['center'])@rotation)[:2]
        side/=np.linalg.norm(side)
        if side[0]<0:side=-side
        body=q[(np.linalg.norm(q[:,:2],axis=1)<1.08)&(q[:,2]>.08)]
        errors.append(abs(np.max(body[:,:2]@side)/ref-e['radius']))
    return np.asarray(errors)
b0,b1=side_error(old),side_error(new)
print('held side error',np.median(b0),np.median(b1),sum(b1<b0),len(b1))
out=y.copy()
out[:,2]=a.height/(2*rad)-out[:,2]
w=out@a.axes.T*rad+a.center
p=D/'circle10.ply'
write_mesh_ply(p,w,f,c)
vv,ff,cc=read_ascii_mesh_ply(p)
assert np.array_equal(f,ff) and np.array_equal(c,cc) and np.allclose(w,vv,atol=1e-6)
def normals(vertices):
    i,j,k=vertices[f].astype(float).transpose(1,0,2)
    return np.cross(j-i,k-i)
before,after=normals(v),normals(vv)
valid=np.linalg.norm(before,axis=1)>1e-12
orient=(before[valid]*after[valid]).sum(1)/(before[valid]**2).sum(1)
print('min orientation',orient.min(),'flips',sum(orient<=0))
assert orient.min()>0
print('sha256',hashlib.sha256(p.read_bytes()).hexdigest())
