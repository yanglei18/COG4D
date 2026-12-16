"""RGB-derived R5–G04 pose lineage. All inputs are local to this trial."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json,sys
import numpy as np
from scipy.spatial import cKDTree
from cog4d.contracts import SequenceManifest,TrackManifest,HypothesisArtifactRecord
from cog4d.full_config import GroundingConfig
from cog4d.grounding import solve_track_grounding,planar,visible_track as vt
from cog4d.grounding import visible_mask as vm
from cog4d.grounding.models import PoseState
from cog4d.visualization.artifacts import ArtifactLoader
from cog4d.runtime.grounding_replay import _load_hypotheses
from cog4d.io.mesh import read_ascii_mesh_ply,read_ascii_ply_vertices
from cog4d.io.artifacts import sha256_file as sha
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed

kernel=Path("/opt/cog4d/goal03_20261215/shape/silhouette.py")
assert sha(kernel)=="16b9b0a2b75ceb6c48476f8a2291b4cd9e4de180a1c586fdeb874de68990d204"
sys.path.insert(0,str(kernel.parent))
import silhouette
assert Path(silhouette.__file__)==kernel

B=Path.cwd()
D=B/"base"
V=B/"goal02_20261215/visible"
R=B/"goal03_20261215/retry"
C=B/"goal03_20261215/completion/combined"
Q=B/"goal04_20261215/final/separate"
read=lambda p:json.loads(p.read_bytes())
registry=read(B/"round3/seven.json")["scenes"]
jobs=read(B/"goal14_20261215/completion/plan.json")
assert len(jobs)==16 and len(registry)==7
retry_slots=(3,5,7,8,4)
def save(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("x") as f:json.dump(d,f,allow_nan=False,indent=1)

def check(path,h):
    assert sha(path)==h,path
    return path

def root(t):
    return (B/t["root"]).parent/"full/run"

def dataset(t):
    r=root(t);u=t["uid"]
    manifest=read(check(r/"full_run_manifest.json",read(r/"full_run_complete.json")["full_run_manifest_sha256"]))
    check(r/"track_manifest.json",t["tracks_sha"])
    tr=TrackManifest.read_json(r/"track_manifest.json")
    raw=next(x for x in tr.tracks if x.track_uid==u)
    seq=SequenceManifest.read_json(r/"inputs/sequence_manifest.json")
    cfg=GroundingConfig(**read(r/"grounding_manifest.json")["grounding_config"])
    rec=tuple(HypothesisArtifactRecord.from_dict(x) for x in manifest["hypotheses"] if x["track_uid"]==u)
    hs=_load_hypotheses(loader=ArtifactLoader(r),records=rec,sequence=seq,tracks=tr)[raw.track_id]
    accepted={(o.frame_index,o.frame_id) for o in raw.observations if o.status.value=="accepted"}
    hs=tuple(h for h in hs if len(h.canonical_points)>=cfg.min_correspondences and (h.frame_index,h.frame_id) in accepted and h.track_uid==u)
    return r,raw,cfg,hs

def packed(poses):
    return {str(i):dict(rotation=p.rotation.tolist(),translation=p.translation.tolist()) for i,p in poses.items()}

def states(d):
    return {int(i):PoseState(np.array(p["rotation"]),np.array(p["translation"])) for i,p in d.items()}

def surface(mesh,u):
    v,f,_=read_ascii_mesh_ply(mesh)
    return sample_mesh_surface(v,f,32768,stable_seed(0,u))

def pan_update(r,u,mesh,q,poses):
    """R7 pan uses a common RNG over both tracks, then accepts only mask-supported updates."""
    geom=read(r/"geometry_manifest.json")["frames"]
    tracks=read(r/"track_manifest.json")["tracks"]
    assert len(geom)==len(poses)==151
    rng=np.random.default_rng(0)
    v=read_ascii_mesh_ply(mesh)[0].astype(float)*q["scale"]
    candidates=[]
    def arr(a):return np.load(check(r/a["path"],a["sha256"]),mmap_mode="r")
    for i,g in enumerate(geom):
        a=arr(g["local_raw"])
        for track in tracks:
            o=track["observations"][i]
            assert o["frame_index"]==i
            xyz=a[arr(o["owned_mask"])]
            xyz=xyz[(xyz[:,2]>0)&np.isfinite(xyz).all(1)]
            ids=rng.choice(len(xyz),3072,replace=False)
            if track["track_uid"]==u:
                x=xyz[ids].astype(np.float32).astype(float)
        candidates.append(None)
        if not q["evidence"][str(i)]["mask"]:continue
        T=np.array(g["t_world_from_camera"])
        U,_,Vt=np.linalg.svd(T[:3,:3])
        A=U@Vt;b=T[:3,3]
        p=poses[i]
        local=PoseState(A.T@p.rotation,A.T@(p.translation-b))
        refined=vm.refine_visible_pose(v,local,x)
        if refined is None or refined.after>=.98*refined.before:continue
        rot=p.rotation if np.allclose(local.rotation,refined.pose.rotation) else A@refined.pose.rotation
        candidates[i]=PoseState(rot,A@refined.pose.translation+b)
    smooth=vm.smooth_mask_updates([poses[i] for i in range(len(poses))],candidates,v.mean(0))
    return {i:(p if candidates[i] is not None else poses[i])for i,p in enumerate(smooth)}

def pre(t):
    s,u,k=t["scene"],t["uid"],t["index"]
    r,raw,cfg,hs=dataset(t)
    item=next(x for x in read(r/"full_scene.json")["tracks"] if x["track_uid"]==u)
    a=item["canonical_mesh"]["artifact"]
    mesh=check(r/a["path"],a["sha256"])
    label=raw.semantic_label
    if k in (10,11,14):
        q=read(D/("mask_"+s)/"joint.json")["tracks"][u]
        assert q["status"]=="joint" and q["mesh_sha256"]==sha(mesh)
        poses=states(q["poses"]);scale=q["scale"]
        if s=="pan":poses=pan_update(r,u,mesh,q,poses)
    else:
        sol=solve_track_grounding(hs,replace(cfg,selection_algorithm="direct_robust_scale_v1"))
        poses={o.frame_index:o.pose for o in sol.observations}
        scale=sol.shared_scale
        assert set(poses)=={o["frame_index"] for o in item["trajectory"]["observations"]}
    if k==12:
        mesh=B/"round6/shape/bottle.ply"
    if k==2:
        mesh=B/"round7/shape/book85.ply"
        assert read(B/"round7/shape/decision.json")["gate"]["selected"]=="book85"
        surf=surface(mesh,u)
        prior=surf*item["shared_scale"]
        _,basis=np.linalg.eigh(np.cov(prior.T))
        save(B/"goal_20261215/thickness/heights.json",dict(mesh=sha(mesh),basis=basis.tolist()))
        tr=next(x for x in read(r/"track_manifest.json")["tracks"] if x["track_uid"]==u)
        frames=read(r/"geometry_manifest.json")["frames"]
        strict={};cam={};fallback={}
        def arr(a):return np.load(check(r/a["path"],a["sha256"]),mmap_mode="r")
        for o in tr["observations"]:
            i=o["frame_index"]
            if i not in poses:continue
            a=o["owned_world_partial"]
            pts=read_ascii_ply_vertices(check(r/a["path"],a["sha256"]))[0]
            if len(pts)>=256:
                strict[i]=pts.astype(float)
                cam[i]=np.asarray(frames[i]["t_world_from_camera"])[:3,3]
        train=set(read(B/"round7/shape/decision.json")["train"])
        init=planar.refine_planar_track(surf*scale,strict,cam,poses,train)
        for o in tr["observations"]:
            i=o["frame_index"]
            if i not in poses or i in init.supported:continue
            w=arr(frames[i]["world_raw"]);z=arr(frames[i]["local_raw"])[...,2]
            valid=arr(o["owned_mask"]) & np.isfinite(w).all(-1) & np.isfinite(z) & (z>0)
            if valid.sum()>=256:fallback[i]=w[valid].astype(float)
        result=planar.refine_planar_track(surf*scale,strict,cam,poses,train,fallback_observations=fallback)
        assert np.array_equal(result.axis_transform,np.eye(3))
        poses=result.poses
    gaps=sorted({o.frame_index for o in raw.observations if o.status.value=="accepted"}-set(poses))
    print("G01",s,k,label,len(poses),gaps,flush=True)
    return dict(label=label,scale=scale,poses=packed(poses),asset=str(mesh.relative_to(B)),mesh=f"{s}/{u}/canonical.ply",
                mesh_sha256=sha(mesh),missing=gaps,root=str(r.relative_to(B)),source=sha(r/"full_run_manifest.json"))

def visible(t):
    s,u,k=t["scene"],t["uid"],t["index"]
    r,raw,cfg,hs=dataset(t)
    tr=read(R/(s+".json"))["tracks"][u]
    check(r/"full_run_manifest.json",tr["source"])
    if k in retry_slots:
        delta=read(R/f"retry{retry_slots.index(k)}/delta.json")
        assert delta["track_uid"]==u and delta["scale"]==tr["scale"] and delta["mesh_sha256"]==tr["mesh_sha256"]
        assert not set(delta["poses"]).intersection(tr["poses"])
        if k==3:
            assert set(delta["poses"])=={"83"}
            tr["poses"].update(delta["poses"])
    mesh=check(B/tr["asset"],tr["mesh_sha256"])
    v,f,_=read_ascii_mesh_ply(mesh)
    data=dict(vertices=v,faces=f)
    geom=read(r/"geometry_manifest.json")["frames"]
    whole=next(x for x in read(r/"track_manifest.json")["tracks"] if x["track_uid"]==u)
    obs={o["frame_index"]:o for o in whole["observations"]}
    stored=defaultdict(list);groups=defaultdict(list)
    for h in hs:groups[h.frame_index].append(h)
    for h in read(r/"full_run_manifest.json")["hypotheses"]:
        if h["track_uid"]!=u:continue
        a=h["correspondence_hypothesis"]
        q=read(check(r/a["path"],a["sha256"]))["scene_points"]
        stored[h["frame_index"]].append(np.load(check(r/q["path"],q["sha256"]),allow_pickle=False))
    poses=states(tr["poses"])
    scale=tr["scale"]
    frames={};counts={}
    for i in poses:
        if i not in obs:continue
        def arr(a):return np.load(check(r/a["path"],a["sha256"]),mmap_mode="r")
        T=np.asarray(geom[i]["t_world_from_camera"])
        xyz=arr(geom[i]["local_raw"])[arr(obs[i]["owned_mask"])]
        xyz=xyz[np.isfinite(xyz).all(1)&(xyz[:,2]>0)]
        seed=stable_seed(0,u+":"+str(i))
        x=xyz[np.random.default_rng(seed).permutation(len(xyz))[:8192]]
        if i in stored:
            tree=cKDTree(np.vstack(stored[i]))
            x=x[tree.query(x@T[:3,:3].T+T[:3,3])[0]>1e-5*scale]
        x=x[:4096];counts[str(i)]=len(x)
        if len(x)>=256:
            data["x"+str(i)]=x;data["T"+str(i)]=T
            frames[i]=vt.VisibleFrame(x,T,tuple(groups[i]),stable_seed(0,f"{u}:{i}"))
    folder=V/s;folder.mkdir(exist_ok=True,parents=True)
    path=folder/(u+".npz")
    with path.open("xb") as fo:np.savez_compressed(fo,**data)
    rec=dict(cache=sha(path),label=tr["label"],geometry=sha(r/"geometry_manifest.json"),track=sha(r/"track_manifest.json"),
             source=sha((B/t["root"])/"full_run_manifest.json"),full=tr["source"],mesh=sha(mesh),n=counts,pose_count=len(poses))
    surf=sample_mesh_surface(v,f,32768,stable_seed(0,u))*scale
    result=vt.refine_visible_track(surf,scale,poses,frames,huber_delta=cfg.huber_delta)
    tr["poses"]=packed(result.poses)
    if k in retry_slots and k!=3:tr["poses"].update(delta["poses"])
    if k==12:
        assert read(B/"round8/bottle/decision.json")["gate"]["selected"]=="ref145"
        mesh=B/"round8/bottle/ref145.ply"
        tr.update(asset=str(mesh.relative_to(B)),mesh_sha256=sha(mesh))
        surf=surface(mesh,u)*scale
    vf={i:vt.VisibleFrame(fr.camera_points,fr.world_from_camera,(),stable_seed(0,f"{u}:{i}")) for i,fr in frames.items()}
    fit=silhouette.fit_silhouette(surf,states(tr["poses"]),vf,seed=0)
    ok=bool(fit.errors and fit.errors["scale"]<.95*fit.errors["base"] and 3*fit.wins["scale"]>=2*fit.validation_count)
    tr.update(initial_scale=scale,scale=scale*fit.isotropic if ok else scale)
    print("G03",s,k,len(tr["poses"]),ok,flush=True)
    return tr,rec

def refit(t):
    s,u,k=t["scene"],t["uid"],t["index"]
    tr=read(C/s/"poses.json")["tracks"][u]
    if k==2:
        gate=read(B/"goal04_20261215/book/decision.json")
        if gate["choice"]=="joint":
            p=B/"goal04_20261215/book/joint.ply"
            tr.update(asset=str(p.relative_to(B)),mesh_sha256=sha(p))
            return tr
    if k==12 or tr["initial_scale"]==tr["scale"]:return tr
    a=tr["scale"];poses=states(tr["poses"])
    surf=surface(check(B/tr["asset"],tr["mesh_sha256"]),u)*a
    with np.load(check(V/s/(u+".npz"),read(V/(s+".json"))["tracks"][u]["cache"]))as z:
        frames={i:vt.VisibleFrame(z["x"+str(i)],z["T"+str(i)],(),stable_seed(0,f"{u}:{i}")) for i in poses if "x"+str(i) in z}
        result=vt.refine_visible_track(surf,a,poses,frames,huber_delta=.01,reselect=False)
    tr["poses"]=packed(result.poses)
    return tr

def main(mode):
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map({"pre":pre,"poses":visible,"scale":refit}[mode],jobs))
    dst={"pre":R,"poses":C,"scale":Q}[mode]
    idx={};total=0
    if mode=="pre":
        retry=[dict(scene=jobs[k]["scene"],uid=jobs[k]["uid"],missing=rows[k]["missing"],file=rows[k]["root"]+"/track_manifest.json") for k in retry_slots]
        assert [len(q["missing"]) for q in retry]==[1,7,14,2,1],retry
        save(R/"remaining.json",dict(tracks=retry))
    for s in registry:
        subset={t["uid"]:rows[i] for i,t in enumerate(jobs) if t["scene"]==s}
        if mode=="poses":
            save(V/(s+".json"),dict(code=sha(V/"extract.py"),tracks={u:r[1] for u,r in subset.items()}))
            subset={u:r[0] for u,r in subset.items()}
        count=sum(len(t["poses"]) for t in subset.values());total+=count
        file=dst/(s+".json") if mode=="pre" else dst/s/"poses.json"
        save(file,dict(tracks=subset))
        idx[s]=dict(file=str(file.relative_to(dst)),sha256=sha(file),tracks=len(subset),poses=count)
    print(mode,total,flush=True)
    assert total==(1917 if mode=="pre" else 1940)
    save(dst/"index.json",dict(scenes=idx,script=sha(Path(__file__))))
    if mode=="scale":save(dst.parent/"split_result.json",dict(index=sha(dst/"index.json")))

if __name__=="__main__":main(sys.argv[1])
