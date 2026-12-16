"""Weight a rigid-radius proposal by temporal drift relative to systematic disagreement."""
from source8 import *
from scipy.optimize import least_squares
from concurrent.futures import ProcessPoolExecutor

Q = D / 'samples'
info = read(Q / 'inputs.json')
for key, name in [('src', 'prepare'), ('project', 'project'), ('source', 'source8')]:
    assert info[key] == sha(D / (name + '.py'))
meta = {(r['s'],r['u']):r for r in info['rows']}

def norm(x):
    return np.linalg.norm(x,axis=-1)

def fit(z,i,pts,y,r):
    uv = z['u'+str(i)]
    rays = np.c_[(uv+.5)/[1920,1080],np.ones(len(uv))] @ z['K']
    rays /= norm(rays)[:,None]
    # Express center in units of one radius. Tangent lines have distance 1.
    def residual(c):
        return norm(np.cross(rays,c))-1
    seed = y/r
    for scale in [.12,.032]:
        seed = least_squares(residual,seed,loss='cauchy',f_scale=scale,
                             max_nfev=32).x
    fraction = np.mean(abs(residual(seed))<.055)
    if fraction<.48 or norm(seed*r-y)>.35*norm(y):
        return
    # Along each visible ray, use its near sphere intersection only.
    radii = norm(pts)
    v = pts/radii[:,None]
    d = norm(np.cross(v,seed))
    ok = d<.85
    if ok.sum()<128:
        return
    distance = v[ok]@seed-np.sqrt(1-d[ok]**2)
    measured = np.median(radii[ok]/distance)
    if .70*r<measured<1.35*r:
        return seed,measured,fraction

def candidate(key):
    s,u=key
    t=scenes[s][u]
    r=record(s,u)
    x=cloud(s,u)
    center=np.linalg.lstsq(np.c_[2*x,np.ones(len(x))],(x*x).sum(1),rcond=None)[0][:3]
    d=norm(x-center)
    radius=d.mean()
    r.update(cv=float(d.std()/radius),accepted=False)
    if r['cv']>=.05:
        return r
    a=meta[key]
    frames=[]
    with np.load(checked(Q/a['file'],a['sha256'])) as z:
        for i,pts,R,c in observations(s,u,t):
            if 'u'+str(i) not in z or len(pts)<256:
                continue
            y=R@center+c
            result=fit(z,i,pts,y,radius)
            if result is not None:
                frames.append((i,z['T'+str(i)],y,*result))
    if len(frames)<max(20,.6*len(t['poses'])):
        return r
    estimates=np.array([f[4] for f in frames])
    shared=np.median(estimates)
    mad=np.median(abs(estimates-shared))/shared
    if mad>.08 or not .8<shared/radius<1.2:
        return r
    poses=t['poses'].copy()
    log=[]
    # Trigger a change when the fixed-size constraint is violated more than the
    # model's systematic discrepancy. Smoothly attenuate both scale and motion.
    scatter=1.4826*mad
    bias=abs(np.log(shared/radius))
    weight=float(scatter**2/(scatter**2+bias**2+1e-12))
    factor=1.+weight*(shared/radius-1.)
    # Preserve the original world center for every invalid or missing observation.
    for k,p in t['poses'].items():
        offset=np.array(p['rotation'])@center
        poses[k]=dict(p,translation=(p['translation']+(1-factor)*offset).tolist())
    for i,T,y,seed,measured,fraction in frames:
        # A rigid radius makes contour angular size an independent depth estimate.
        Y=seed*shared
        p=poses[str(i)]
        delta=weight*(T[:3,:3]@(Y-y))
        if norm(delta)>1.5*shared:
            continue
        p['translation']=(p['translation']+delta).tolist()
        log.append([i,float(measured),float(fraction),float(norm(delta))])
    path=D/'adaptive'/(s+'_'+u+'.json')
    output(path,poses)
    r.update(accepted=True,weight=weight,posefile=path.name,posehash=sha(path),scale=t['scale']*factor,
             radius=float(radius),shared=float(shared),mad=float(mad),frames=log)
    print(s,u,len(log),len(poses),radius,shared,mad,flush=True)
    return r

if __name__=='__main__':
    (D/'adaptive').mkdir()
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(candidate,keys))
    lock('adaptive',rows,__file__,inputs=sha(Q/'inputs.json'))
