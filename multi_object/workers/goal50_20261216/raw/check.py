"""Validate each proposal against its trial, input hashes and selected seed."""
from pathlib import Path
import sys,json,hashlib

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

rows=[]
if sys.argv[1]=="g06":
    setup=read(Path("setup.json"))
    assert sha(Path("../../round3/seven.json"))==setup["archive"]
    for tag,t in setup["calls"].items():
        for i,job in enumerate(t["trials"].split(",")):
            track,idx,seed=map(int,job.split("-"))
            rows.append((tag,i,t["track"],track,idx,seed,None))
    assert len(rows)==28
else:
    plan=read(Path("plan.json"))
    assert len(plan)==16
    for slot in range(2,10):
        for i,(t,j) in enumerate((t,j) for t in plan if t["slot"]==slot for j in t["jobs"]):
            rows.append(("batch"+str(slot),i,t["uid"],t["track_id"],j["idx"],j["seed"],j))
    assert len(rows)==64, "original G14 plan has 64 unique requests; inspect changed references"

verified=[]
for tag,i,uid,track,idx,seed,spec in rows:
    assert Path(tag+".status").read_text().strip()=="0"
    p=Path(tag)/f"{i:02d}.json"
    r=read(p)
    assert (r["track_uid"],r["track_id"],r["idx"],r["random_seed"])==(uid,track,idx,seed)
    assert r["actual_reference_frame"]==r["input"]["frame_id"] and r["profile"]=="full_reproducible_completion"
    if spec:
        assert r["plan_sha"]==sha(Path("plan.json"))
        for k in ("mask_sha256","pointmap_sha256","rgb_sha256"):
            assert spec[k]==r["input"][k]
    assert p.with_suffix(".ply").name==r["mesh"] and sha(p.with_suffix(".ply"))==r["sha256"]
    verified.append(dict(tag=tag,proposal=i,frame=idx,seed=seed,uid=uid,record=sha(p),mesh=r["sha256"]))
with Path("verified.json").open("x") as f:
    json.dump(verified,f,indent=1)
print(len(verified),"verified")
