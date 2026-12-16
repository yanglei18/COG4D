"""Use one geometry registration per track for both solver arms. Predictions only."""
from pathlib import Path
import numpy as np,sys,time
from concurrent.futures import ProcessPoolExecutor
W=Path(__file__).resolve().parent
P=W.parents[1]/'goal36_20261216'
sys.path.insert(0,str(P/'fit'))
from shared import B,sha,check,read,save,header,Z,selected,install
wheel=install(Z,'2c0584e99babb7e05cfe985b15c96359fe66b859d36734f9c2b1d60f7574e569')
from cog4d.completion.registration import align_completions
from cog4d.evaluation.geometry import stable_seed,sample_mesh_surface
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
Q=P/'stages/steps.json'
orig=read(Q,'ddc13d4e5e0e6084cdb008bce8150bd8bdc62b056af9255f0412d6fce091111d')
assert orig['script']==sha(Q.parent/'predict.py') and orig['wheel']==wheel
old={(t['s'],t['u']):t for t in selected['rows'] if t['model']=='history'}
def solve(i):
    t=orig['rows'][i]
    s,u=t['s'],t['u'];h=old[s,u]
    vc,fc,cc=read_ascii_mesh_ply(check(B/h['path'],h['mesh']))
    v,f,_=read_ascii_mesh_ply(check(B/t['path'],t['mesh']))
    seed=stable_seed(0,u+':candidate')
    target=sample_mesh_surface(v,f,32768,seed)
    src=sample_mesh_surface(vc,fc,32768,seed)
    a=align_completions(src,target)
    assert np.linalg.det(a.pose.rotation)>.9999 and a.scale>0
    verts=a.apply(vc.astype(float));out=W/f'registered{i}.ply'
    assert not out.exists()
    write_mesh_ply(out,verts,fc,cc)
    w,fw,cw=read_ascii_mesh_ply(out)
    assert np.allclose(verts,w,atol=2e-6) and np.array_equal(fc,fw) and np.array_equal(cc,cw)
    print(i,s,u,a.error,time.ctime(),flush=True)
    return dict(i=i,s=s,u=u,src=h['mesh'],anchor=t['mesh'],file=out.name,mesh=sha(out),scale=a.scale,
        R=a.pose.rotation.tolist(),t=a.pose.translation.tolist(),error=a.error)
if __name__=='__main__':
    assert len(old)==len(orig['rows'])==16
    with ProcessPoolExecutor(6)as pool:reg=list(pool.map(solve,range(16)))
    save(W/'plan.json',dict(**header(__file__),poses=sha(Q),wheel=wheel,rows=reg))
    print(sha(W/'plan.json'),time.asctime(),flush=True)
