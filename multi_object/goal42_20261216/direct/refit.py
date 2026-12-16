"""Replace only the optimizer recipe with the eight-step solver. Reuse the exact held samples."""
import sys,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'fit'
M=HERE.parent/'match'
F=HERE.parents[1]/'goal36_20261216/fit'
assert all(hashlib.sha256((F/(n+'.py')).read_bytes()).hexdigest()==h for n,h in [
('shared','b003d061e6c3e83fb33438044f20cf5d3e8936657c67d64196ec3c759c9d5899'),
('held','e66a23b09011bb06a75f6201263e699d307509da7f33eb57b7ee9aa849b830b6'),
('dense','1767315265a0f7615e46d8d7a1f8aa4dcae6dc262ab1d6fb129979db08400581')])
sys.path.insert(0,str(F))
from dense import *
def solve(slot,variant):
    assert variant=='fresh'
    pred=OLD/f'{variant}{slot}.json'
    obj=read(pred)
    assert obj['script']==sha(OLD/'solve.py') and obj['common']==sha(F/'shared.py')
    r=obj['row'];s,u=r['s'],r['u']
    assert r['slot']==slot and r['valid']>0
    path=B/r['folder']/'objects'/u/'canonical.ply'
    v,f,_=read_ascii_mesh_ply(check(path,r['mesh']))
    mesh=sample_mesh_surface(v,f,8192,stable_seed(0,u))
    t=lock['scenes'][s]
    with np.load(check(G/(s+'.npz'),t['hash']))as z:T,X=z['T'],z['X']
    src={};dst={}
    prior_path=OLD/f'pred_fresh{slot}.json'
    old=read(prior_path)
    assert old['source']==sha(pred) and old['mesh']==r['mesh'] and old['slot']==slot
    assert old['script']==sha(OLD/'refit.py') and old['kernel']==sha(F/'dense.py')
    sample=check(OLD/f'points_fresh{slot}.npz',old['points'])
    frames={int(i):k for i,k in old['frames'].items()}
    with np.load(sample) as z:pairs={k:z[k] for k in z}
    assert {str(i) for i in frames}==set(pairs)
    stats=old['stats']
    for i in frames:
        q=pairs[str(i)].astype(float);seed=stable_seed(0,u+':'+str(i))
        src[i]=VisibleFrame(q[:,:3],T[i],(),seed)
        dst[i]=VisibleFrame(q[:,3:],X[i],(),seed)
    factor=model['scenes'][s]['tracks'][u]['factor']
    assert old['depth']==factor and obj['orig_cfg']['max_iterations']==8
    assert obj['orig_cfg']['selection_algorithm']=='direct_current_state_argmin_v1'
    control={k:shifted(k,q,frames,src,dst,t['ratio'],factor)for k,q in r['poses'].items()}
    assert control==old['balanced_corrected']
    corrected={k:shifted(k,q,frames,src,dst,t['ratio'],factor)for k,q in r['native']['poses'].items()}
    joint,n=neighbor(mesh,frames,corrected['joint'],dst,factor)
    frame,l=individual(mesh,frames,corrected['framewise'],dst,X,factor)
    assert joint.keys()==corrected['joint'].keys() and frame.keys()==corrected['framewise'].keys()
    report=HERE/f'pred_{variant}{slot}.json'
    save(report,dict(**header(__file__),kernel=sha(F/'dense.py'),held=sha(F/'held.py'),wheel=wheel,points=sha(sample),
         arm=variant,s=s,u=u,slot=slot,source=sha(pred),mesh=r['mesh'],path=str(path.relative_to(B)),depth=factor,
         frames=frames,stats=stats,poses=dict(framewise=frame,joint=joint),direct_corrected=corrected,control=sha(prior_path),fitted=[l,n]))
    print(slot,s,variant,l,n,sha(report),time.ctime(),flush=True)
if __name__=='__main__':solve(int(sys.argv[1]),sys.argv[2])
