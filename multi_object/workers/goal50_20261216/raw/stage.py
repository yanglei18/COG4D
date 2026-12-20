"""Bind frozen proposal algorithms to one G50 trial. No old prediction files."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

TRACKS = [
 [
  "ball",
  "track_9ba69066a7d2b7054feb"
 ],
 [
  "box_spin",
  "track_d22b1d59f6f7d009890a"
 ],
 [
  "multi_obj_ball",
  "track_00476966743aab86acf4"
 ],
 [
  "multi_obj_ball",
  "track_311e0bd7cc979e730284"
 ],
 [
  "multi_obj_ball",
  "track_39ce404be965f1768a2e"
 ],
 [
  "multi_obj_ball",
  "track_684084c13d404c2c4509"
 ],
 [
  "multi_obj_ball",
  "track_d22b1d59f6f7d009890a"
 ],
 [
  "multi_obj",
  "track_573512b6edb1fc0a9fad"
 ],
 [
  "multi_obj",
  "track_9ba69066a7d2b7054feb"
 ],
 [
  "multi_obj",
  "track_c97df880d0eafc548cb6"
 ],
 [
  "pan",
  "track_6c5ba3c114ac43218024"
 ],
 [
  "pan",
  "track_97ef5fa5609d33a29aaf"
 ],
 [
  "pyriamid_spin",
  "track_95779886dbec30018bec"
 ],
 [
  "pyriamid_spin",
  "track_d22b1d59f6f7d009890a"
 ],
 [
  "spin",
  "track_97ef5fa5609d33a29aaf"
 ],
 [
  "spin",
  "track_f182847e6b9ea35099c1"
 ]
]
B = Path("/opt/cog4d")
trial = Path.cwd().parents[1]
stage = sys.argv[1]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
base = B / Path.cwd().relative_to(trial)
registry = read(trial/"round3/seven.json")["scenes"]
assert len(registry)==7

def pinned(name,h):
    p=base/name
    assert sha(p)==h,p
    return p.read_text()

def emit(name,text):
    with Path(name).open("x") as f:
        f.write(text)

def route(scene,bottle=False):
    row=registry[scene]
    root=trial/("round5/shape/bottle/run" if bottle else "round3/runs/"+row["run"]+"/run")
    assert (root.parent/"status").read_text().strip()=="0"
    assert read(root/"full_run_manifest.json")["foundation_sha"]==sha(root/"run_manifest.json")
    if not bottle:
        assert sha(root/"full_run_manifest.json")==row["manifest_hash"]
    return root

if stage=="g06":
    launch=pinned("launch.sh","2099e51386aaf651f17f0ce978d03716223d199ec9ffe7396378169984cd6701")
    complete=pinned("complete.py","fbbdbc65ba33a2a4c8043ae1e36761d76e53de6f457867efbf1dba8a07b4c048")
    emit("setup.py",pinned("setup.py","eec74c75b1f5d80efafbb2e8e96c6820e7f40d13bd5dd792a6366ce27cf751d1"))
    tasks={}
    for tag in ("pan__pan","multi_obj__book","multi_obj_ball__book","box_spin__box",
                "multi_obj_ball__box","pyriamid_spin__box","spin__box"):
        s,label=tag.split("__")
        root=route(s)
        tracks=read(root/"track_manifest.json")
        t,=[t for t in tracks["tracks"] if t["semantic_label"]==label and [s,t["track_uid"]] in TRACKS
            and (tag!="multi_obj_ball__box" or t["track_uid"]==TRACKS[6][1])]
        idx=t["track_id"]
        dec=tracks["reference_decisions"][idx]
        assert t["track_uid"]==dec["track_uid"]
        scores={}
        for c in dec["candidates"]:
            j=c["frame_index"]
            if c["accepted"] and j//10%2==0:
                o=t["observations"][j]
                assert o["frame_index"]==j
                scores[j]=int(np.load(root/o["raw_mask"]["path"],allow_pickle=False).sum())
        tasks[tag]=[idx]+[int(max(group,key=scores.get)) for group in np.array_split(sorted(scores),4)]
    emit("tasks.json",json.dumps(tasks,indent=1))
    complete=complete.replace("../../goal05_20261215/",str(B)+"/goal05_20261215/")
elif stage=="g14":
    launch=pinned("launch.sh","9ae09f721d6b95965b92ac0c7e559dbc7a62de4589237bd0121fccf123abe78d")
    complete=pinned("complete.py","04877403748d196cb3ac14e68c0bbcf0d4b81b9c2a3da80cb28b54f960b4ef13")
    complete=complete.replace("root/'goal13_","Path('"+str(B)+"')/'goal13_")
    plan=pinned("plan.py","80fdbb4f98a14def096e6c0a7e63be91ba884fc1cab2e6a92e979176d133d8a2")
    routes={}
    for i,(s,u) in enumerate(TRACKS):
        routes.setdefault(s,{})[u]=str(route(s,i==12))
    # Preserve G14 iteration order and all scoring, seeds and path checks.
    plan=plan[:plan.index("D=json.load")]+ "D="+repr(routes)+"\n"+plan[plan.index("for s,m in D.items()"):]
    plan=plan[:plan.index("  fp=B/")]+"  root=Path(t)\n"+plan[plan.index("  rec=json.load"):]
    emit("plan.py",plan)
else:
    raise ValueError(stage)
emit("complete.py",complete)
emit("launch.sh",launch.replace('V="$R/../'+str(base.relative_to(B))+'"','V="$PWD"'))
assert 'V="$PWD"' in Path("launch.sh").read_text()
