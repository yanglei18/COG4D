"""Real MASt3R inference. Rebuild one full candidate cache per supported mask track."""
import sys,json,shutil,platform,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace,asdict
from functools import cached_property
import numpy as np
from cog4d.cli import load_full_config
from cog4d.pipeline import correspondence_stage as cs
from cog4d.pipeline.full import managed_backend,create_backend,backend_mapping,correspondence_config_hash
from cog4d.contracts.geometry import GeometryManifest,ArrayArtifact
from cog4d.contracts.mesh import CompletionTransform
from cog4d.contracts.tracks import TrackObservationRecord
from cog4d.contracts.reference import ReferenceDecision
from cog4d.io.artifacts import sha256_file as sha,atomic_write_json
from cog4d.correspondence.depth_support import coherent_depth_support
from cog4d.completion.artifacts import commit_canonical_mesh
D=Path.cwd()
B=D.parents[1]
package=B/'goal19_20261215/package/recovery'
G35=B/'goal35_20261216/shape'
H=B/'goal17_20261215/rebuild'
out=D/sys.argv[1]
def check(p,h):
 assert sha(p)==h,p
 return p
def read(p):return json.loads(p.read_bytes())
wheel=check(next(package.glob('*.whl')),'d4cc58103d57c9294f5f1cfb926aef121e02538b2ac598e0561d3e3906f57c82')
assert Path(cs.__file__).is_relative_to(package/'installed')
cfg=load_full_config('full_pi3_area',package/'installed/share/cog4d/configs')
cfg=replace(cfg,matching=replace(cfg.matching,options={**cfg.matching.options,'observation_batch_size':24}))
assert cfg.foundation.pipeline.coherent_depth_retry and not cfg.foundation.pipeline.reference_fallback
proof=check(package.parents[1]/'rebuild/verified.json','36ddfb7d0dd7f31913804b9e26757e960e49089b40b10a7401783c21244b32fd')
selection=read(proof)
slot=int(sys.argv[2])
t=selection['rows'][slot]
assert slot==t['index']
mode='G42_rematch'
uid=t['uid'];s=t['scene'];r=B/t['root']
assert 0<=slot<16 and sys.argv[1]==f'm{slot}a'
record_file=check(B/t['record'],t['record_sha'])
batch=record_file.parent
q=read(record_file)
assert q['plan_sha']==t['plan_sha'] and q['idx']==t['preferred'] and q['sha256']==t['mesh']
assert q['random_seed']==0
W=B/'goal37_20261216/swap'
manifest=check(W/'plan.json','d97995b07951978e3e1dd7345cff12d83a9a104e65c2c0c2542b8405b2b1c0ec')
receipt=check(B/'goal38_20261216/edges/lock.json','1d8cb74e504271bbf1e0f080e85eb42c0b95049fb2b17e911849739b6e62a34b')
ref=read(manifest)['rows'][slot]
assert (ref['i'],ref['s'],ref['u'])==(slot,s,uid)
path=check(W/ref['file'],ref['mesh'])
src=next(a for a in read(receipt)['rows'] if (a['s'],a['u'])==(s,uid))
assert src['src']==ref['mesh']
if 'file'in src:
 path=check(receipt.parent/src['file'],src['mesh'])
assert (slot==9)==('file'in src)
updated=dict(path=str(path.relative_to(B)),mesh=sha(path),source='G38_edge' if slot==9 else 'G37_registered')
change=read(D/f'change{slot}.json')
assert change['slot']==slot and change['prior']==updated['mesh']
proposal=check(D.parent/change['path'],change['mesh'])
updated=dict(path=str(proposal.relative_to(B)),mesh=sha(proposal),source=change['method'])
assert sha(D.parent/change['evidence'])==change['receipt']
base_path=check(batch/q['mesh'],q['sha256'])
q=dict(q,original_sha256=q['sha256'],original_mesh=q['mesh'],mesh=updated['path'],sha256=updated['mesh'],postprocess=updated['source'],asset_base='iteration_root')
assert q['input']['pointmap_sha256']==t['jobs'][0]['pointmap_sha256']
assert q['checkpoint_id']=='c2170f3ce4bb9219fe8c6ba36e1f6be87d8d077c7b530f693e32360cbf45ec4d'
print('launch',s,uid,mode,q['idx'],q['sha256'],flush=True)
tm=read(check(r/'track_manifest.json',t['tracks_sha']))
track=next(a for a in tm['tracks'] if a['track_uid']==uid)
cert=ReferenceDecision.from_dict(t['decision'])
orig=cs.CompletionManifest.read_json(r/'completion_manifest.json')
old=next(o for o in orig.objects if o.track_uid==uid)
mesh=check(B/q['mesh'],q['sha256'])
v,f,c=cs.read_ascii_mesh_ply(mesh)
m=commit_canonical_mesh(out,track_uid=uid,vertices=v,faces=f,colors=c,metadata=q)
assert m['mesh']['sha256']==q['sha256']
def artifact(a,key):
 h=m[key]
 return replace(a,path=h['path'],sha256=h['sha256'],byte_count=h['size_bytes'])
a=old.mesh
record=replace(a,artifact=artifact(a.artifact,'mesh'),metadata_artifact=artifact(a.metadata_artifact,'metadata'),**{k:m[k] for k in ['vertex_count','face_count','bounds_min','bounds_max']})
from cog4d.contracts import completion_job_key
q['logical_job_key']=completion_job_key(**{k:q[k]for k in ['track_uid','input_hash','config_hash','random_seed','checkpoint_id']})
obj=replace(old,mesh=record,transform=CompletionTransform.from_dict(q['transform']),**{k:q[k]for k in ['input_hash','config_hash','logical_job_key','actual_reference_frame','random_seed','checkpoint_id']})
completion=NS(sequence_id=orig.sequence_id,backend=orig.backend,objects=(obj,))
atomic_write_json(out/'canonical_record.json',obj.to_dict())
info=read(r/'geometry_manifest.json')['frames']
geo=GeometryManifest.read_json(r/'geometry_manifest.json')
def arr(item):
 return np.load(check(r/item['path'],item['sha256']),mmap_mode='r')
N=B/'goal10_20261215/match/native'
source=read(check(N/'lock.json',selection['native']))['scenes'][s]
pr=read(check(H/'preparation.json','02ef2a9a41af4bd3f3322cbeb88a0224b09df93d5720847f67e10e6651243f08'))
assert pr['src']==selection['native']
idx=np.load(check(H/'idx.npy',pr['idx']))
confidence_full=np.load(check(H/(s+'.npy'),pr['conf'][s]),mmap_mode='r')
with np.load(check(N/(s+'.npz'),source['hash']))as z:
 local,world,poses=[z[k]for k in ['xyz','w','T']]
assert len(local)==len(world)==len(poses)==len(confidence_full)==len(info)
class Frame:
 def __init__(self,i):
  self.frame_index=i;self.frame_id=info[i]['frame_id']
  self.coordinate=geo.frames[i].coordinate
  self.c2w=poses[i].astype(np.float64)
 @cached_property
 def world_points(self):return world[self.frame_index].reshape(-1,3)[idx]
 @cached_property
 def pointmap(self):return local[self.frame_index].reshape(-1,3)[idx]
 @cached_property
 def confidence(self):return confidence_full[self.frame_index]
frames=[Frame(i)for i in range(len(info))]
seq=read(check(r/'inputs/sequence_manifest.json',source['manifest']))
assert all(a['camera_id']=='cam1' and a['frame_id']==b.frame_id for a,b in zip(seq['frames'],frames,strict=True))
support={a['i']:a for a in t['support']}
assert seq['sequence_id']==t['seq']==orig.sequence_id
sequence=NS(sequence_id=t['seq'],frames=[NS(frame_id=f['frame_id'],frame_index=f['frame_index'],rgb_path=check(Path(f['rgb_path']),f['sha256']),timestamp=f['timestamp']) for f in seq['frames']])
records=[];obs=[]
for o in track['observations']:
 item=TrackObservationRecord.from_dict(o)
 i=item.frame_index
 mask=arr(o['raw_mask']);owned=arr(o['owned_mask'])
 obs.append(NS(frame_id=item.frame_id,frame_index=i,score=o['score'],mask=mask))
 z=o['owned_mask'];src=check(r/z['path'],z['sha256']);dest=out/z['path']
 dest.parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(src,dest)
 x=frames[i];saved=support[i];count=saved['count']
 assert count==np.count_nonzero(mask & (x.confidence>=cfg.foundation.pipeline.min_confidence))
 extra=None
 if saved['matching'] is not None:
  extra=owned & (x.confidence>=cfg.foundation.pipeline.matching_fallback_confidence)
 elif saved['retry'] is not None:
  extra=coherent_depth_support(owned,x.pointmap[...,2],x.world_points,x.confidence,min_support=cfg.foundation.pipeline.min_support)
 artifact_extra=None
 if saved['extra_sha'] is not None:
  assert extra is not None and hashlib.sha256(extra.tobytes()).hexdigest()==saved['extra_sha']
  artifact_extra=item.owned_mask if np.array_equal(extra,owned) else cs.array_artifact(out,'support/'+item.frame_id+'.npy',extra)
 accepted=count>0 or artifact_extra is not None
 item=replace(item,status=cs.ObservationStatus.ACCEPTED if accepted else cs.ObservationStatus.REJECTED,reason_code=None if accepted else 'insufficient_valid_support',matching_support=artifact_extra if saved['matching'] is not None else None,retry_support=artifact_extra if saved['retry'] is not None else None,valid_point_count=count,valid_point_ratio=count/max(1,item.mask_pixel_count),camera_local_partial=None,world_partial=None,owned_camera_local_partial=None,owned_world_partial=None)
 records.append(item)
print('loaded',len(obs),sum(o.status is cs.ObservationStatus.ACCEPTED for o in records),flush=True)
tr=NS(track_id=t['track_id'],track_uid=uid,observations=tuple(obs))
track_manifest=NS(tracks=(NS(track_uid=uid,observations=records),),reference_decisions=(cert,))
with managed_backend(create_backend('matching',cfg.matching.name,backend_mapping(cfg.matching,correspondence_config_hash(cfg),option_overrides={'artifact_root':str(out)}))) as matcher:
 result=cs.run_correspondence_stage(sequence=sequence,geometry=NS(frames=frames),tracks=NS(tracks=(tr,)),track_manifest=track_manifest,completion=completion,matcher=matcher,config=cfg,output_root=out)
hs=result.hypotheses_by_track.get(tr.track_id,())
assert all(h.track_uid==uid and h.render_request is not None for h in hs)
data=[dict(sequence_id=h.sequence_id,track_uid=h.track_uid,frame_id=h.frame_id,frame_index=h.frame_index,candidate_index=h.candidate_index,hypothesis_sha256=h.hypothesis_sha256,timestamp_seconds=h.timestamp_seconds,observation_confidence=h.observation_confidence,render_request=h.render_request.to_dict(),size=len(h.weights)) for h in hs]
np.savez_compressed(out/'cache.npz',metadata=np.frombuffer(json.dumps(data).encode(),dtype='u1'),x=np.concatenate([h.canonical_points for h in hs]) if hs else np.empty((0,3)),y=np.concatenate([h.scene_points for h in hs]) if hs else np.empty((0,3)),w=np.concatenate([h.weights for h in hs]) if hs else np.empty(0))
report=dict(change=sha(D/f'change{slot}.json'),slot=slot,refined_mesh_path=q['mesh'],base_mesh=q['original_sha256'],source=updated['source'],refined_manifest=sha(manifest),receipt=sha(receipt),scene=s,uid=uid,mode=mode,seed=0,mesh=q['sha256'],reference=t['preferred'],source_pi3=source['hash'],preparation=sha(H/'preparation.json'),env=[platform.python_version(),np.__version__],wheel=sha(wheel),proof=sha(proof),script=sha(Path(__file__)),cache=sha(out/'cache.npz'),src=[sha(r/name)for name in ['geometry_manifest.json','track_manifest.json','completion_manifest.json','inputs/sequence_manifest.json']],config=correspondence_config_hash(cfg),grounding=asdict(cfg.grounding),n=len(obs),valid=len({h.frame_index for h in hs}),hypotheses=len(hs),points=sum(len(h.weights)for h in hs),timing=read(out/'diagnostics/correspondence_timings.json'))
atomic_write_json(out/'report.json',report)
print('finished',report['valid'],report['hypotheses'],report['points'],flush=True)
