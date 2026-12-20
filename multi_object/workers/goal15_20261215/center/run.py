"""Test robust temporal center fitting on single-camera predictions, no reference or scores."""
from inputs import *
from scipy.linalg import solveh_banded

def centers(raw,t,span):
    delta=np.diff(t)
    dt=delta/np.median(delta)
    a,c=1/dt[:-1],1/dt[1:]
    b=-a-c
    def norm(x):return np.linalg.norm(x,axis=1)
    def diff(x):return a[:,None]*x[:-2]+b[:,None]*x[1:-1]+c[:,None]*x[2:]
    # 1-sigma observation noise assumed 2% of object diameter.
    # Motion: half this deviation per time step, allow abrupt genuine turns.
    data=.02*span
    motion=data*.5
    def huber(x):return np.where(x<1,x*x/2,x-.5).sum()
    def loss(v):return float(huber(norm(v-raw)/data)+huber(norm(diff(v))/motion))
    costs=[loss(raw)]
    x=raw.copy()
    for it in range(64):
        w=1/np.maximum(norm(x-raw)/data,1)
        q=(data/motion)**2/np.maximum(norm(diff(x))/motion,1)
        band=np.zeros((3,len(t)))
        band[0]=w
        band[0,:-2]+=q*a*a;band[0,1:-1]+=q*b*b;band[0,2:]+=q*c*c
        band[1,:-2]+=q*a*b;band[1,1:-1]+=q*b*c
        band[2,:-2]+=q*a*c
        y=solveh_banded(band,w[:,None]*(raw-raw[0]),lower=True)+raw[0]
        costs.append(loss(y))
        assert costs[-1]<=costs[-2]+1e-8
        change=norm(y-x).max()
        x=y
        if change<1e-5*span:break
    return x,dict(before=costs[0],after=costs[-1],iterations=it+1,change=float(change/span),shift=np.quantile(norm(x-raw)/span,[.5,.95,1]).tolist(),jerk_before=np.quantile(norm(diff(raw))/span,[.50,.95,1]).tolist(),jerk_after=np.quantile(norm(diff(x))/span,[.50,.95,1]).tolist())

def work(k):
    s,u=k;track=tracks[k]
    poses=track['poses'];scale=track['scale']
    v,f,_=read_ascii_mesh_ply(meshes[k])
    cloud=sample_mesh_surface(v,f,8192,stable_seed(0,u))*scale
    mu=cloud.mean(axis=0)
    span=2*np.sqrt(np.var(cloud,axis=0).sum())
    t=np.array(sorted(map(int,poses)))
    states=[poses[str(i)]for i in t]
    points=np.array([np.array(q['rotation'])@mu+q['translation']for q in states])
    if len(t)>3:target,stats=centers(points,t,span)
    else:target,stats=points,{}
    raw={};new={}
    for i,j in enumerate(t):
        p=states[i]; fid=f'{j:05d}'
        raw[fid]=dict(scale=scale,rotation=p['rotation'],translation=p['translation'])
        new[fid]=dict(raw[fid],translation=(np.array(p['translation'])+(target[i]-points[i])).tolist())
    print(s,track['label'],len(t),stats.get('iterations'),flush=True)
    return dict(s=s,u=u,label=track['label'],mesh=sha(meshes[k]),stats=stats,poses=dict(g14=raw,irls=new))

if __name__=='__main__':
    with ProcessPoolExecutor(8)as pool:rows=list(pool.map(work,tracks))
    with (D/'pred.json').open('x')as f:json.dump(dict(script=sha(Path(__file__)),loader=sha(D/'inputs.py'),wheel=sha(wheel),rows=rows),f,allow_nan=False)
