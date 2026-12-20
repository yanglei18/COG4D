"""Each frozen mesh gets fresh MASt3R inputs and two different motion solves."""
from pathlib import Path
import hashlib,sys
HERE=Path(__file__).resolve().parent
M=HERE.parent/'match'
H36=HERE.parents[1]/'goal36_20261216/fit'
assert hashlib.sha256((H36/'shared.py').read_bytes()).hexdigest()=='b003d061e6c3e83fb33438044f20cf5d3e8936657c67d64196ec3c759c9d5899'
sys.path.insert(0,str(H36))
from shared import *
from dataclasses import asdict
from collections import defaultdict
check(H/'paired.py',solved['script'])
sys.path.insert(0,str(H))
import paired
wheel=install(paired.PACKAGE,paired.WHEEL_SHA)
from cog4d.cli import load_full_config
cfg=load_full_config('full_pi3_area',paired.INSTALL/'share/cog4d/configs').grounding
assert json.loads(json.dumps(asdict(cfg)))==solved['configs']['joint']==solved['configs']['framewise']
assert (cfg.selection_algorithm,cfg.max_iterations)==('direct_completion_balanced_v1',32)

from cog4d.full_config import GroundingConfig
orig_cfg=GroundingConfig(**solved['configs']['original_joint'])
assert asdict(orig_cfg)==solved['configs']['original_framewise']
assert (orig_cfg.selection_algorithm,orig_cfg.max_iterations)==('direct_current_state_argmin_v1',8)
base_path=B/'goal37_20261216/swap/plan.json'
base=read(base_path,'d97995b07951978e3e1dd7345cff12d83a9a104e65c2c0c2542b8405b2b1c0ec')
edges_path=B/'goal38_20261216/edges/lock.json'
edges=read(edges_path,'1d8cb74e504271bbf1e0f080e85eb42c0b95049fb2b17e911849739b6e62a34b')
def run(i):
    r,t=solved['rows'][i],plans[i]
    s,u=r['s'],r['u']
    h=base['rows'][i]
    e=next(v for v in edges['rows'] if (v['s'],v['u'])==(s,u))
    assert h['s']==s and h['u']==u and h['mesh']==e['src']
    geometry=e.get('mesh',h['mesh']) if 'file'in e else h['mesh']
    change=read(M/f'change{i}.json')
    assert change['prior']==geometry and change['slot']==i
    check(M.parent/change['evidence'],change['receipt'])
    geometry=change['mesh']
    check(M.parent/change['path'],geometry)
    root=M/f'm{i}a'
    f=root/'report.json'
    previous=read(H/r['folder']/'report.json',r['report'])
    assert (M/f'm{i}a.status').read_text().strip()=='0'
    a=read(f)
    assert (a['slot'],a['scene'],a['uid'],a['mesh'],a['base_mesh'])==(i,s,u,geometry,r['mesh'])
    assert a['mode']=='G42_rematch' and a['change']==sha(M/f'change{i}.json') and a['seed']==0 and a['proof']==solved['proof']
    assert a['wheel']==paired.WHEEL_SHA and a['script']==sha(M/'match.py')=='b1826c2b9316b58bafde801c601ebab3766ea645847eb0ff39b5b2147a674375'
    assert a['reference']==t['preferred'] and a['refined_manifest']==sha(base_path) and a['receipt']==sha(edges_path)
    assert a['cache']!=r['cache']
    for k in ('source_pi3','preparation','src','n','reference'):assert a[k]==previous[k],(i,k)
    assert a['timing']==read(root/'diagnostics/correspondence_timings.json')
    check(root/'objects'/u/'canonical.ply',a['mesh'])
    hs=paired.load(root,a)
    groups=defaultdict(list)
    for h in hs:
        assert h.track_uid==u and h.render_request is not None
        groups[h.frame_id].append(h)
    assert len(groups)==a['valid']
    result={}
    for variant,config in [('native',orig_cfg),('balanced',cfg)]:
        out={};logs={}
        for key in ('joint','framewise'):
            batches=[hs] if key=='joint' else [tuple(groups[k])for k in sorted(groups)]
            out[key],logs[key]=paired.solve_batches(batches,config)
        result[variant]=dict(poses=out,logs=logs)
    return dict(s=s,u=u,slot=i,mesh=a['mesh'],folder=str(root.relative_to(B)),report=sha(f),
                cache=a['cache'],valid=a['valid'],n=a['n'],candidates=len(hs),pairs=a['points'],
                poses=result['balanced']['poses'],logs=result['balanced']['logs'],native=result['native'])
if __name__=='__main__':
    i=int(sys.argv[1])
    pred=run(i)
    save(HERE/f'fresh{i}.json',dict(**header(__file__),wheel=wheel,config=asdict(cfg),orig_cfg=asdict(orig_cfg),row=pred))
    print(i,pred['valid'],pred['candidates'],pred['pairs'],{k:len(v)for k,v in pred['poses'].items()},flush=True)
