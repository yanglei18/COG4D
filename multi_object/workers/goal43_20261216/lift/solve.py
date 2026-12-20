"""Same candidates, measured poses only on convergence. The old SHA identifies the source match."""
from prepare import *
from dataclasses import replace,asdict
from collections import defaultdict
check(H/'paired.py',solved['script'])
sys.path.insert(0,str(H))
import paired
wheel=install(paired.PACKAGE,paired.WHEEL_SHA)
from cog4d.full_config import GroundingConfig
from cog4d.grounding import solve_track_grounding
cfg=GroundingConfig(**solved['configs']['original_joint'])
assert asdict(cfg)==solved['configs']['original_framewise']
assert (cfg.selection_algorithm,cfg.max_iterations)==('direct_current_state_argmin_v1',8)
proof=read(W/'lock.json','941cc11874c03197e85b37b40306969418147ce86ece4beeaa9c3fa7da28d0ab')
check(W/'prepare.py',proof['script'])
check(W/'inputs.json',proof['inputs'])
def load(i):
    r,d,root,rep=inputs(i)
    hs=paired.load(root,rep)
    z=proof['rows'][i]
    assert z['i']==i and r['cache']==z['cache'] and rep['mesh']==z['mesh']
    with np.load(check(W/f'points{i}.npz',z['points']))as f:y=f['y']
    new=[];j=0
    for h in hs:
        end=j+len(h.weights)
        new.append(replace(h,scene_points=y[j:end]))
        j=end
    assert j==len(y) and len(hs)==len(new)
    return r,d,hs,tuple(new)
def frames(hs):
    byframe=defaultdict(list)
    for h in hs:byframe[h.frame_id].append(h)
    return [tuple(byframe[k]) for k in sorted(byframe)]
def joint(batch,c):
    trace=[]
    sol=solve_track_grounding(batch,c,trace=trace)
    steps=[m for m in trace if m['event']=='accepted_iteration']
    assert steps and len(steps)==sol.iterations
    poses={}
    if sol.converged:
        for o in sol.observations:
            scale=sol.shared_scale if c.scale_mode=='shared' else o.scale
            assert scale is not None
            poses[o.frame_id]=dict(scale=scale,rotation=o.pose.rotation.tolist(),translation=o.pose.translation.tolist(),sha=o.hypothesis_sha256)
    desc=dict(converged=bool(sol.converged),iterations=int(sol.iterations),
         stalled=[int(a['iteration'])for a in steps if a['no_descent_step']],init=trace[0]['objective_terms'],
         last=steps[-1]['objective_terms'],terminal_stall=bool(steps[-1]['no_descent_step']),cfg=asdict(c))
    return poses,desc
variants=dict(raw=cfg,no_rot=replace(cfg,temporal_rotation_weight=0.),
     no_temporal=replace(cfg,temporal_rotation_weight=0.,temporal_translation_weight=0.),
     fixed=replace(cfg,reassign_hypotheses=False),free=replace(cfg,scale_mode='per_observation'))
def run(i):
    r,d,hs,alt=load(i)
    poses={};trace={}
    for name,batch in [('raw_fw',hs),('relift_fw',alt)]:
        poses[name],trace[name]=paired.solve_batches(frames(batch),cfg)
        if name=='raw_fw':
            assert poses[name]==r['native']['poses']['framewise'] and trace[name]==r['native']['logs']['framewise']
    for name,c in [*variants.items(),('relift',cfg)]:
        poses[name],trace[name]=joint(alt if name=='relift' else hs,c)
        if name=='raw':assert poses[name]==r['native']['poses']['joint']
    result=dict(i=i,s=r['s'],u=r['u'],k=len(hs),n=r['n'],poses=poses,trace=trace)
    path=W/f'solve{i}.json'
    save(path,dict(**header(__file__),wheel=wheel,lock=sha(W/'lock.json'),row=result))
    print(i,r['s'],[len(t)for t in poses.values()],time.ctime(),flush=True)
    return sha(path)
if __name__=='__main__':
    with ProcessPoolExecutor(16)as pool:h=list(pool.map(run,range(16)))
    report=W/'solved.json'
    save(report,dict(**header(__file__),wheel=wheel,lock=sha(W/'lock.json'),outputs=h))
    print('done',sha(report),flush=True)
