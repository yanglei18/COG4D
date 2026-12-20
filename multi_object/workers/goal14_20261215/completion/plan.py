"""Select references from frozen RGB-derived masks and predicted depths only."""
import numpy as np,hashlib
from statistics import median
import json
from pathlib import Path
B=Path.cwd().parents[1]
def sha(f):
 return hashlib.sha256(f.read_bytes()).hexdigest()
out=[]
trace=[]
def score_track(rows):
 # Confidence gates are inherited from the original segmentation pass. Rank
 # stable untruncated silhouettes, normalizing their area by object distance.
 depth=median(q["depth"] for q in rows if q["depth"]>0)
 for q in rows:
  quality=q["owned"]**2/max(1,q["area"])
  q["area_metric"]=quality*min(1.25,q["depth"]/depth)**2*(.25 if q["edge"] else 1.)
 for q in rows:
  near=[x["area_metric"] for x in rows if abs(q["idx"]-x["idx"])<=2]
  q["score"]=(q["area_metric"]*median(near))**.5
 return max(rows,key=lambda q:(q["score"],-q["idx"]))["idx"]
D=json.load(open(B/"goal07_20261215/joint/locked.json"))['scenes']
for s,m in D.items():
 for u,t in m.items():
  fp=B/'goal05_20261215/grounding'/(s+'_'+u+'.json') if t['mode']=='R3' else B/'goal04_20261215/grounding/pyriamid_spin_bottle.json'
  d=json.load(open(fp));root=Path(d['root'])
  rec=json.load(open(root/'completion_manifest.json'))
  z=next(o for o in rec['objects'] if o['track_uid']==u)
  tracks=json.load(open(root/'track_manifest.json'))
  txn=next(q for q in tracks['tracks']if q['track_uid']==u)
  cand=next(q for q in tracks['reference_decisions'] if q['track_uid']==u)
  eligible=cand['ordered_eligible_frame_ids']
  idx=int(z['actual_reference_frame'])
  seq=json.load(open(root/'inputs/sequence_manifest.json'))
  geo=json.load(open(root/'geometry_manifest.json'))
  obs={o['frame_index']:o for o in txn['observations']}
  rows=[]
  for c in cand['candidates']:
   if not c['accepted']:continue
   j=c['frame_index']
   o=obs[j]
   mask=np.load(root/o['owned_mask']['path'],mmap_mode='r')
   sel=np.flatnonzero(mask)
   local=np.load(root/geo['frames'][j]['local_raw']['path'],mmap_mode='r')
   dep=local.reshape(-1,3)[sel[::max(1,len(sel)//1024)],2]
   good=dep[np.isfinite(dep)&(dep>0)]
   rows.append(dict(idx=j,area=o['mask_pixel_count'],owned=len(sel),edge=o['touches_border'],
              depth=float(np.median(good)) if len(good) else 0.,ratio=c['valid_ratio']))
  assert idx in {row['idx'] for row in rows}
  ref=score_track(rows)
  assert z['random_seed']==0
  slot=len(out)%8+2
  item=dict(scene=s,uid=u,root=str(root.relative_to(B)),track_id=txn['track_id'],seq=seq['sequence_id'],
           slot=slot,index=len(out),baseline=idx,proposal=ref,old_sha=z['mesh']['artifact']['sha256'],
           tracks_sha=sha(root/'track_manifest.json'),jobs=[])
  for j,seed in dict.fromkeys([(idx,0),(ref,0),(idx,42),(ref,42)]):
   f=seq['frames'][j];o=obs[j];g=geo['frames'][j]
   assert f['frame_id']==o['frame_id']==g['frame_id']
   mask=o['raw_mask'];coord=g['local_raw']
   assert sha(root/mask['path'])==mask['sha256'] and sha(root/coord['path'])==coord['sha256'] and sha(Path(f['rgb_path']))==f['sha256']
   item['jobs'].append(dict(idx=j,seed=seed,frame_id=f['frame_id'],rgb_path=f['rgb_path'],
        mask_path=item['root']+'/'+mask['path'],pointmap_path=item['root']+'/'+coord['path'],rgb_sha256=f['sha256'],
        mask_sha256=mask['sha256'],pointmap_sha256=coord['sha256']))
  out.append(item);trace.append(rows)
  print(s,u[:10],idx,ref,len(rows),flush=True)
assert len(out)==16
for name,data in [('plan',out),('trace',trace)]:
 Path(name+'.json').write_text(json.dumps(data,sort_keys=True,allow_nan=False))
print('planned',sum(len(x['jobs']) for x in out),sha(Path('plan.json')))
