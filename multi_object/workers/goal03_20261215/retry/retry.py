"""Repeat R8 MASt3R retries for remaining accepted observations."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
import cog4d.pipeline.correspondence_stage as cs
from cog4d.cli import load_full_config
from cog4d.pipeline.full import managed_backend,create_backend,backend_mapping,correspondence_config_hash
from cog4d.contracts.geometry import GeometryManifest
from cog4d.grounding.optimizer import _refine_poses,residuals,_normalized_huber
from cog4d.io.artifacts import sha256_file
from cog4d.decomposition.frame_processing import _matching_support

out=Path(sys.argv[1]).resolve()
out.mkdir()
base=Path('../..').resolve()
cfg=load_full_config('full_match_retry',base/'round3/configs')
hashes={}
def checked(p,h=None):
    p=p.resolve()
    value=sha256_file(p)
    assert h is None or h==value
    hashes[str(p)]=value
    return p
def read(p):
    return json.loads(checked(p).read_text())
def arr(a):
    return np.load(checked(r/a['path'],a['sha256']),allow_pickle=False)

job=[x for x in read(Path('remaining.json'))['tracks'] if x['missing']][int(sys.argv[2])]
r=(base/job['file']).parent
uid=job['uid']
g01=read(Path(job['scene']+'.json'))['tracks'][uid]
scale=g01['scale']
missing=job['missing']
t=next(t for t in read(r/'track_manifest.json')['tracks'] if t['track_uid']==uid)
obs={o['frame_index']:o for o in t['observations'] if o['status']=='accepted'}
assert sorted(set(obs)-set(map(int,g01['poses'])))==missing
frames=read(r/'inputs/sequence_manifest.json')['frames']
c=cs.CompletionManifest.read_json(checked(r/'completion_manifest.json'))
obj=next(x for x in c.objects if x.track_uid==uid)
track=read(r/'grounding'/uid/'grounded_track.json')
assert obj.random_seed==0
assert set(x['frame_index'] for x in track['trajectory']['observations'])==set(map(int,g01['poses']))
assert obj.mesh.artifact.sha256==track['canonical_mesh']['artifact']['sha256']==g01['mesh_sha256']
old=read(r/'correspondence_manifest.json')['hypotheses']
assert not any(h['track_uid']==uid and h['frame_index'] in missing for h in old)
vertices,faces,colors=cs.read_ascii_mesh_ply(checked(r/obj.mesh.artifact.path,obj.mesh.artifact.sha256))
geo=read(r/'geometry_manifest.json')['frames']
meta=GeometryManifest.read_json(r/'geometry_manifest.json')
def frame(i):
    a=geo[i]
    return SimpleNamespace(world_points=arr(a['world_raw']),confidence=arr(a['confidence_probability']),
        c2w=np.array(a['t_world_from_camera']),coordinate=meta.frames[i].coordinate)
def strict(x):
    return cs._scene_support_mask(x,min_confidence=cs._scene_confidence_threshold(cfg))
ri=int(obj.actual_reference_frame)
ref=frame(ri)
initial=cs._completion_initial_placement(completion=c,completed=obj,geometry_by_id={obj.actual_reference_frame:ref},source=cfg.rendering.coarse_placement_source)
renderer=cs.CandidateRenderer.from_mesh(vertices=vertices,faces=faces,colors=colors,config=cfg.rendering,base_placement=initial,up_axis_index=cs._up_axis_index(obj))
reference=ref.world_points[strict(ref)&arr(obs[ri]['owned_mask'])].astype(float)
policy=cfg.foundation.pipeline
g=cfg.grounding
assert policy.matching_fallback_confidence==.3 and policy.retry_failed_matching
def one(i,matcher):
    f=frames[i]
    fid=f'{i:05}'
    o=obs[i]
    assert f['frame_id']==o['frame_id']==fid
    s=frame(i)
    s.pointmap=arr(geo[i]['local_raw'])
    s.validity=np.isfinite(s.pointmap).all(-1)&(s.pointmap[...,2]>0)&np.isfinite(s.world_points).all(-1)&(s.confidence>=0.)
    owned=arr(o['owned_mask'])
    strict_mask=strict(s)
    strict_n=int((strict_mask&owned).sum())
    mask=_matching_support(s,owned,strict_n,policy)
    prior=sorted((r/'correspondences'/uid/fid).glob('candidate_*/pair_match.json'))
    row=dict(frame_index=i,frame_id=fid,owned=int(owned.sum()),strict=strict_n,raw=int(arr(o['raw_mask']).sum()),
             prior_pairs=[len(read(path)['matches']) for path in prior],retry_pixels=0 if mask is None else int(mask.sum()),
             candidates=[],accepted=False)
    print('SUPPORT',row,flush=True)
    if mask is None:
        row['reason']='insufficient_input'
        return row
    partial=s.world_points[mask]
    placement=cs.translate_placement_between_partials(initial,reference_partial=reference,current_partial=partial)
    valid=strict_mask|mask
    projection=cs.estimate_projection_dlt(s.world_points,valid)
    candidates=renderer.render(scene_partial=partial,source_mask=mask,projection=projection,initial_placement=placement)
    rgb=cs._read_rgb(checked(Path(f['rgb_path']),f['sha256']),expected_shape=mask.shape)
    pending=[cs._materialize_pair_match(sequence_id=c.sequence_id,track_id=obj.track_id,track_uid=uid,frame_id=fid,frame_index=i,
        timestamp_seconds=f['timestamp'],observation_confidence=o['score'],rgb=rgb,source_mask=mask,scene_validity=valid,
        scene=s,completed=obj,candidate=cand,canonical_points=renderer.canonical_points,
        placement_source='completion_reference_delta_recenter_v1',pose_cue_sha256=None,retry=True,output_root=out) for cand in candidates]
    assert len(pending)==3
    payloads=cs._match_requests(matcher,tuple(p.request for p in pending))
    for j,(p,payload) in enumerate(zip(pending,payloads,strict=True)):
        _,h=cs._lift_and_persist(pending=p,payload=payload,min_correspondences=g.min_correspondences,output_root=out)
        cand=dict(candidate=j,usable=False)
        row['candidates'].append(cand)
        if h is None: continue
        try:
            pose,=_refine_poses({i:h},scale,g,(i,),smooth=False)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            cand['reason']='invalid_fit'
            continue
        res=residuals(h.canonical_points,h.scene_points,scale,pose)
        loss=_normalized_huber(res,h.weights,g.huber_delta)
        cand.update(usable=True,loss=float(loss),support=len(res),inliers=int((res<=g.inlier_threshold).sum()),
                    hypothesis_sha256=h.hypothesis_sha256,rotation=pose.rotation.tolist(),translation=pose.translation.tolist())
    valid=[a for a in row['candidates'] if a['usable']]
    if not valid:
        row['reason']='no_usable_hypothesis'
        return row
    best=min(valid,key=lambda x:(x['loss'],x['candidate']))
    if best['inliers']<g.min_correspondences:
        row['reason']='insufficient_winner_inliers'
        return row
    row.update(**best,accepted=True)
    return row
rows=[]
with managed_backend(create_backend('matching',cfg.matching.name,backend_mapping(cfg.matching,correspondence_config_hash(cfg),option_overrides={'artifact_root':str(out)}))) as matcher:
    for i in missing:
        row=one(i,matcher)
        print('RESULT',i,row['accepted'],row.get('candidate'),row.get('inliers'),row.get('reason'),flush=True)
        (out/f'{i:05}.json').write_text(json.dumps(row,indent=2,allow_nan=False))
        rows.append(row)
for path in out.rglob('*'):
    if path.is_file():checked(path)
for path in [Path('retry.py'),Path('launch.sh'),Path(cs.__file__),base/'round3/src/cog4d/decomposition/frame_processing.py',
             base/'round3/configs/full_match_retry.yaml',base/'round3/configs/full_support_recovery.yaml']:
    checked(path)
delta={str(a['frame_index']):{k:a[k] for k in ('rotation','translation')} for a in rows if a['accepted']}
result=dict(track_uid=uid,mesh_sha256=g01['mesh_sha256'],scale=scale,original_r3_scale=track['shared_scale'],
            seed=obj.random_seed,reference_frame=obj.actual_reference_frame,missing=missing,rows=rows,poses=delta,
            min_correspondences=g.min_correspondences,min_support=policy.min_support,min_confidence=policy.min_confidence,
            fallback=policy.matching_fallback_confidence,inlier_threshold=g.inlier_threshold,source_sha256=hashes)
(out/'delta.json').write_text(json.dumps(result,indent=2,allow_nan=False))
