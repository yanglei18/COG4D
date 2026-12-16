"""Choose four proposals per eligible non-axially symmetric track before seeing any outcome."""
from pathlib import Path
import json,numpy as np
from cog4d.io.artifacts import sha256_file as sha
B=Path.cwd().parents[1]
read=lambda p:json.loads(p.read_bytes())
plan=read(Path('tasks.json'));meta={}
for tag,(idx,*ii) in plan.items():
    s,label=tag.split('__')
    info=read(B/'round3/seven.json')['scenes'][s]
    root=B/'round3/runs'/info['run']/'run'
    assert info['signal']=='cam1' and sha(root/'full_run_manifest.json')==info['manifest_hash']
    tr=read(root/'track_manifest.json')
    t=tr['tracks'][idx]; d=tr['reference_decisions'][idx]
    assert t['track_uid']==d['track_uid'] and t['semantic_label']==label
    scores={}
    for a in d['candidates']:
        j=a['frame_index']
        if not a['accepted'] or (j//10)%2:continue
        m=t['observations'][j]['raw_mask']; path=root/m['path']
        assert sha(path)==m['sha256']
        scores[j]=int(np.load(path,allow_pickle=False).sum())
    assert [max(b,key=scores.get)for b in np.array_split(sorted(scores),4)]==ii
    meta[tag]=dict(track=t['track_uid'],scores=scores,manifest=sha(root/'track_manifest.json'),trials=','.join(f'{idx}-{i}-0'for i in ii))
with open('setup.json','x')as f:json.dump(dict(calls=meta,code={p:sha(Path(p))for p in ['complete.py','setup.py','tasks.json','launch.sh']},archive=sha(B/'round3/seven.json')),f,indent=1)
