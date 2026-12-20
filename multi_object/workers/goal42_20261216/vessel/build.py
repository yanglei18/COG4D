"""Preserve the thin shell while fitting a flat base, toroidal fillet and elevated grip."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
TEMP = HERE.parents[1]
sys.path[:0] = [str(TEMP/'cog4d_goal41_20261216/pan'), str(TEMP.parent/'COG4D/src')]
from pan import (D, S, R, a, f, c, v, rad, fit, lock, meas, hits,
                 read_ascii_mesh_ply, write_mesh_ply)

paths = [D/'registered10.ply', D/'circle10.ply', S/'measurement.json',
         R/'lock.json', R.parent/'shape/sample10.npz',
         TEMP/'cog4d_goal08_20261215/geometry/samples/pan_track_6c5ba3c114ac43218024.npz',
         D/'correct.py', D/'pan.py', R/'rounded.py', HERE/'build.py']
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
inputs = {str(p.relative_to(TEMP)):sha(p) for p in paths}
assert sha(paths[1]) == 'f0b5c513d6b77c0b02a8b4eed452cd59934a57890ef942e900e11cfd4c59f706'
base, faces, colors = read_ascii_mesh_ply(paths[1])
assert np.array_equal(faces,f) and np.array_equal(colors,c)
poses, masks = map(np.load,paths[4:6])
assert np.array_equal(poses['i'], np.arange(151))
train, held = fit['train'], fit['held']
assert not set(train)&set(held) and not set(train+held)&set(lock['skip'])
assert len(train)==45 and len(held)==27
frames = {m['i']:m['estimate'] for m in meas}
# Reuse the G41 shell frame from correct.py and its frozen run.log.
origin = np.array([.04813753,.00041143,a.height/(2*rad)-.02309202])
scale = .9837728344797849
def local(w):
    return ((w-a.center)@a.axes/rad-origin)*[1,1,-1]/scale

def smooth(t):
    t = t.clip(0,1)
    return t*t*(3-2*t)

q = local(base)
r = np.linalg.norm(q[:,:2],axis=1)
h = q[:,2]
depth, fillet = fit['height'], fit['curve']
# The outer support in the meridional section is a rounded rectangle.
# Estimate its signed residual along polar rays, pooling azimuths. Both
# sides of the shell receive the same field, including the flat inner floor.
dr, dh = r-1+fillet, h-depth+fillet
dist = np.hypot(dr.clip(0),dh.clip(0))
sdf = dist+np.minimum(np.maximum(dr,dh),0)-fillet
theta = np.arctan2(h,r)
bins = np.linspace(0,np.pi/2,91)
body = (r<1.07)&((q[:,0]>-.8)|(abs(q[:,1])>.4)|(h>.24))
profile = np.array([np.percentile(sdf[body&(abs(theta-t)<np.pi/180)],85) for t in bins])
correction = -np.interp(theta,bins,gaussian_filter1d(profile,2))*smooth((h-.06)/.19)
assert dist[correction!=0].min()>.08
out = q.copy()
out[:,:2] *= (1+correction*dr.clip(0)/np.maximum(dist*r,1e-7))[:,None]
out[:,2] += correction*dh.clip(0)/np.maximum(dist,1e-7)

# Intersect endpoint rays with the elevated plane from the source grip.
# The G37 rim radius normalizes translation and fixes the overall scale.
tip = r>r.max()-.03
elevation = -np.median(h[tip])
def reach(i):
    e=frames[i]
    n=np.asarray(e['normal'])
    center=np.asarray(e['center'])/e['radius']
    uv=masks['u'+str(i)]
    rays=np.c_[(uv+.5)/[1920,1080],np.ones(len(uv))]@masks['K']
    assert np.isfinite(rays).all() and np.max(rays@n)<0
    def intersect(z):
        p=rays*((center@n+z)/(rays@n))[:,None]-center-z*n
        return np.percentile(np.linalg.norm(p,axis=1),99.7)
    assert abs(intersect(0)-e['reach'])<1e-5
    return intersect(elevation)

target = np.median([reach(i) for i in train])
assert .8<target/r.max()<1.2
# Distribute the shortening along the shaft, preserving the cap and rivets.
out[:,0] -= (target-r.max())*smooth((-q[:,0]-1.24)/(r.max()-1.44))
w = ((out*scale*[1,1,-1]+origin)@a.axes.T)*rad+a.center
dest = HERE/'updated.ply'
write_mesh_ply(dest,w,f,c)
vv, ff, cc = read_ascii_mesh_ply(dest)
assert np.allclose(vv,w,atol=1e-6) and np.isfinite(vv).all()
assert np.array_equal(ff,f) and np.array_equal(cc,c)
def normals(vertices):
    i,j,k=vertices[f].astype(float).transpose(1,0,2)
    return np.cross(j-i,k-i)

before,after = normals(v),normals(vv)
orient = (before*after).sum(1)/(before**2).sum(1)
assert orient.min()>0
def validate(y):
    radius=np.linalg.norm(y[:,:2],axis=1)
    grip, support = [], []
    body=(radius<1.08)&(y[:,2]>.15)
    for i in held:
        e=frames[i]
        grip.append(abs(radius.max()-reach(i)))
        n=np.asarray(e['normal'])
        ctr=np.asarray(e['center'])/e['radius']
        z=-n@ctr
        slope=(z+e['height'])/(np.linalg.norm(ctr+z*n)-1)
        azi=(-(ctr+z*n)@poses['R'][i]@a.axes)[:2]
        azi/=np.linalg.norm(azi)
        tangent=np.max(y[body,2]+slope*(y[body,:2]@azi-1))
        support.append(abs(tangent-e['height']))
    samples=np.linspace(-.65,.65,101)
    pairs=hits(y,2,np.c_[np.full_like(samples,.011),samples])
    assert all(len(p)==2 for p in pairs)
    return dict(median_reach_abs_error=np.median(grip),median_tangent_abs_error=np.median(support),
                inner_floor_sd=np.std(np.asarray(pairs)[:,0]),
                min_base_thickness=np.min(np.diff(pairs,axis=1)),tip_radius=radius.max())

data = dict(inputs_sha256=inputs,sha256=sha(dest),track=lock['u'],seed=0,
            train=train,held=held,skip=lock['skip'],height=depth,fillet=fillet,
            tip_elevation=elevation,tip_radius_target=target,units='G41 rim radius',
            vertices=len(v),faces=len(f),min_oriented_area_ratio=orient.min(),
            identical_faces_and_colors=True,original=validate(local(v)),
            circle=validate(q),updated=validate(local(vv)),
            method='G41 circular shell plus a shared meridional displacement for both walls using G38 rounded tangencies, and an elevated tip plane to infer shaft length from cam1.',
            limitations='Assumes circular symmetry and preserves inferred grip elevation. Input checks reuse cam1 rim and estimated pose, not independent 3D measurements. Floor thickness sampled along one chord.')
(HERE/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
for key in ['sha256','tip_elevation','tip_radius_target','original','circle','updated']:
    print(key,data[key])
