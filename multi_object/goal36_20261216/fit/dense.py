"""G19 camera transfer, G21 neighbor pose fit, optional G34 one rigid scale. No evaluator access."""
from held import *
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.grounding.camera_transfer import transfer_track
from cog4d.grounding.depth_consensus import correct_depth
from cog4d.grounding.models import PoseState
from cog4d.grounding.mixed_refinement import refine_mixed_track
from cog4d.grounding import dense_refinement as dense
from cog4d.evaluation.geometry import sample_mesh_surface
from cog4d.io.mesh import read_ascii_mesh_ply
sys.path.insert(0,str(U))
check(U/'uniform.py',selected['kernel'])
import uniform
model=read(B/'goal06_20261215/depth/frozen.json','51d2204a6a91ce345653dff37d4b7daa3f8a2b7de2dd29d67d45d5db33581712')
def shifted(method,q,frames,src,dst,ratio,factor):
    init={i:PoseState(np.array(q[n]['rotation']),np.array(q[n]['translation']))for i,n in frames.items() if n in q}
    scales={i:q[n]['scale']for i,n in frames.items()if n in q}
    out={}
    if not init:return out
    groups=[list(init)] if method=='joint' else [[i] for i in init]
    for ids in groups:
        assert len({scales[i]for i in ids})==1
        a,b=transfer_track(scales[ids[0]],{i:init[i] for i in ids},{i:src[i]for i in ids},{i:dst[i]for i in ids},fallback_ratio=ratio)
        for i,o in b.items():
            scale,v=correct_depth(a,o.translation,dst[i].world_from_camera[:3,3],factor)
            out[frames[i]]=dict(scale=scale,rotation=o.rotation.tolist(),translation=v.tolist())
    assert out.keys()==q.keys()
    return out
def individual(mesh,frames,q,views,X,factor):
    out=dict(q);fitted=0
    for i0 in sorted(frames):
        ids=[i0]
        if frames[i0] in q:
            initial=np.median([q[frames[i]]['scale']for i in ids])/factor
            surface=mesh*initial
            center=surface.mean(axis=0)
            points=surface-center
            size=float(np.ptp(points,axis=0).max())
            def state(i):
                row=q[frames[i]]
                return PoseState(np.array(row['rotation']),np.array(row['translation']))
            valid={i:w for i in ids if (w:=dense._view(views[i],state(i),points,size))is not None}
            if not valid :continue
            k=dense._scale(list(valid.values()),size)
            tree=cKDTree(points*k)
            for i,w in valid.items():
                fit=dense._fit(w,points,tree,size*k,k)
                if fit is not None:
                    rot,xyz=fit
                    trans=X[i,:3,3]+factor*(X[i,:3,:3]@xyz-rot@center*k)
                    out[frames[i]]=dict(scale=float(initial*factor*k),rotation=rot.tolist(),translation=trans.tolist())
                    fitted+=1
    return out,fitted
def neighbor(mesh,frames,q,views,factor):
    if not q:return {},0
    scales={i:q[n]['scale']for i,n in frames.items() if n in q}
    init={i:PoseState(np.array(q[n]['rotation']),np.array(q[n]['translation']))for i,n in frames.items() if n in q}
    assert len(set(scales.values()))==1
    fit=refine_mixed_track(mesh,scales,init,{i:views[i] for i in init},depth_factor=factor,neighbor_refit=True)
    if fit is None:return q,0
    return {frames[i]:dict(scale=fit.shared_scale,rotation=o.rotation.tolist(),translation=o.translation.tolist())for i,o in fit.poses.items()},len(fit.fitted)
def rigid(vertices,faces,u,poses,views,factor):
    if not poses:return {},dict(accepted=False,reason='no_poses')
    scale,={p['scale']for p in poses.values()}
    cloud=sample_mesh_surface(vertices,faces,32768,stable_seed(0,u))*scale
    frames=[]
    for k,p in sorted(poses.items()):
        i=int(k);cam=views[i];T=cam.world_from_camera.astype(float);W=T[:3,:3]
        frames.append((i,cam.camera_points.astype(float)*factor,W.T@np.array(p['rotation']),(np.array(p['translation'])-T[:3,3])@W))
    state=uniform.fit(cloud,frames)
    return uniform.update(poses,state),state
def run(slot,arm):
    kind='fresh' if arm=='rematch' else 'old'
    points=D/f'points_{kind}{slot}.json'
    a=read(points)
    assert a['script']==sha(D/'held.py') and a['common']==sha(D/'shared.py') and a['wheel']==wheel
    r=read(D/f'{kind}{slot}.json',a['source'])['row']
    s,u=r['s'],r['u'];sel=row(selected,s,u)
    digest=sel['mesh'] if arm!='replay' else r['mesh']
    path=B/sel['path'] if arm!='replay' else B/r['folder']/'objects'/u/'canonical.ply'
    v,f,_=read_ascii_mesh_ply(check(path,digest))
    mesh=sample_mesh_surface(v,f,8192,stable_seed(0,u))
    t=lock['scenes'][s]
    with np.load(check(G/(s+'.npz'),t['hash']))as z:T,X=z['T'],z['X']
    frames={int(i):fid for i,fid in a['frames'].items()}
    src={};dst={}
    with np.load(check(B/a['file'],a['hash']))as z:
        for i in frames:
            pairs=z[str(i)].astype(float);seed=stable_seed(0,u+':'+str(i))
            src[i]=VisibleFrame(pairs[:,:3],T[i],(),seed)
            dst[i]=VisibleFrame(pairs[:,3:],X[i],(),seed)
    factor=model['scenes'][s]['tracks'][u]['factor']
    assert sel['factor']==factor
    corrected={k:shifted(k,q,frames,src,dst,t['ratio'],factor)for k,q in r['poses'].items()}
    joint,n=neighbor(mesh,frames,corrected['joint'],dst,factor)
    frame,l=individual(mesh,frames,corrected['framewise'],dst,X,factor)
    if arm=='replay':
        z=read(P/'refined.json','5e94ba2d9fece9d92e5a526891d8aeec54d3cca2fa38b958c77b2a2030010412')
        assert all(q==row(z,s,u)['poses'][k+'_corrected']for k,q in corrected.items())
        h=read(P/'independent.json','d67d748f25b071d3733b3890f7406c434021d99070ec7b4ff31af41bf73cd55a')
        assert frame==row(h,s,u)['poses']['framewise_independent']
        j=read(B/'goal21_20261215/neighbor/solve.json','a7cac855c4164b6393f6660f54e40d974edf98323cf26fd562191563b1e5a429')
        assert joint==row(j,s,u)['poses']['neighbor']
        v,f,_=read_ascii_mesh_ply(check(B/sel['path'],sel['mesh']))
    scaled,state=rigid(v,f,u,joint,dst,factor)
    if arm=='replay':assert scaled==sel['poses'] and state==sel['state']
    assert joint.keys()==scaled.keys()==corrected['joint'].keys() and frame.keys()==corrected['framewise'].keys()
    save(D/f'pred_{arm}{slot}.json',dict(**header(__file__),points=sha(points),kernel=sha(U/'uniform.py'),wheel=wheel,
         arm=arm,s=s,u=u,slot=slot,source=a['source'],mesh=sel['mesh'],dense_mesh=digest,depth=factor,
         poses=dict(framewise=frame,joint=joint,scaled=scaled),state=state,fitted=[l,n]))
    print(slot,s,arm,l,n,state['reason'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
