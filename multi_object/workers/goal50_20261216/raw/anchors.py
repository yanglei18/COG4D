"""Recompute support, bind the frozen G19 frame choices and verify fresh seed-0 anchors."""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZipFile
import numpy as np

B = Path.cwd().parents[1]
D = B/"goal19_20261215/selection"
P = B/"goal17_20261215/rebuild"
N = B/"goal10_20261215/match/native"
A = Path("/opt/cog4d")
PK = A/"goal19_20261215/package"
G = B/"goal14_20261215/completion"
FRAMES = (17,77,38,89,86,89,87,139,74,18,35,31,149,147,104,38)
read = lambda p: json.loads(p.read_bytes())

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check(p,h):
    assert sha(p)==h,p
    return p

def write(p,data):
    with p.open("x") as f:
        json.dump(data,f,allow_nan=False,sort_keys=True)

wheel=check(next(PK.glob("*.whl")),"d9dd36a3b844cadff371e4e7030709a85ac2af5e0f1cc7044526718d66580363")
with ZipFile(wheel) as z:
    for name in z.namelist():
        if name.startswith("cog4d/") and name.endswith(".py"):
            assert z.read(name)==(PK/"installed"/name).read_bytes()
        if "/share/cog4d/configs/" in name:
            assert z.read(name)==(PK/"installed/share"/name.split("/share/")[1]).read_bytes()
sys.path.insert(0,str(PK/"installed"))
from cog4d.cli import load_full_config
from cog4d.decomposition.reference_selection import ReferenceCandidateInput, ReferenceSelectionConfig, mask_border_statistics, select_reference
from cog4d.decomposition.frame_processing import _matching_support
from cog4d.decomposition.pipeline import _selection_contract
from cog4d.correspondence.depth_support import coherent_depth_support
from cog4d.contracts.reference import ReferenceDecision

policy=load_full_config("full_pi3_area",PK/"installed/share/cog4d/configs").foundation.pipeline
assert policy.reference_policy=="sam4d_compat" and not policy.reference_fallback
assert policy.min_confidence==.5 and policy.matching_fallback_confidence==.3
conf=ReferenceSelectionConfig(min_track_frames=policy.min_track_frames,min_track_consecutive_frames=policy.min_consecutive_frames,min_valid_support=policy.min_support)
prep=read(P/"preparation.json")
lut=np.load(check(P/"idx.npy",prep["idx"]),allow_pickle=False)
native=read(check(N/"lock.json",prep["src"]))
assert native["model"]=="pi3" and sum(v["frames"] for v in native["scenes"].values())==991
plan=read(G/"plan.json")
assert [t["index"] for t in plan]==list(range(16))

def scene(s, dry=False):
    n=native["scenes"][s]
    vals=np.load(check(P/(s+".npy"),prep["conf"][s]),mmap_mode="r")
    with np.load(check(N/(s+".npz"),n["hash"])) as z:
        xyz,world=z["xyz"],z["w"]
    assert np.isfinite(xyz).all() and np.isfinite(world).all() and np.min(xyz[...,2])>0
    output=[]
    for t in plan:
        if t["scene"]!=s:continue
        slot=t["index"]
        root=B/t["root"]
        seq=read(check(root/"inputs/sequence_manifest.json",n["manifest"]))
        tr=read(check(root/"track_manifest.json",t["tracks_sha"]))
        track,=[v for v in tr["tracks"] if v["track_uid"]==t["uid"]]
        assert track["track_id"]==t["track_id"] and seq["sequence_id"]==t["seq"]
        candidates=[]; support=[]; obs={}
        for o in track["observations"]:
            i=o["frame_index"]
            obs[i]=o
            assert seq["frames"][i]["frame_id"]==o["frame_id"] and seq["frames"][i]["camera_id"]=="cam1"
            def mask(k):
                a=o[k]
                return np.load(check(root/a["path"],a["sha256"]),allow_pickle=False)
            raw,owned=mask("raw_mask"),mask("owned_mask")
            area=int(raw.sum())
            assert raw.dtype==owned.dtype==np.bool_ and area==o["mask_pixel_count"] and not np.any(owned & ~raw)
            val=vals[i]
            count=int(np.sum(raw & (val>=policy.min_confidence)))
            geo=NS(confidence=val,pointmap=xyz[i].reshape(-1,3)[lut],world_points=world[i].reshape(-1,3)[lut],validity=val>=0)
            extra=_matching_support(geo,owned,count,policy)
            retry=None
            if count==0 and extra is None:
                retry=coherent_depth_support(owned,geo.pointmap[...,2],geo.world_points,val,min_support=policy.min_support)
            border=mask_border_statistics(raw)
            candidates.append(ReferenceCandidateInput(o["frame_id"],i,area,area,count,border_band_ratio=border.border_band_ratio,bbox_touched_sides=border.touched_sides))
            used=extra if extra is not None else retry
            support.append(dict(i=i,count=count,matching=None if extra is None else int(extra.sum()),
                         retry=None if retry is None else int(retry.sum()),extra_sha=None if used is None else hashlib.sha256(used.tobytes()).hexdigest()))
        d=select_reference(candidates,policy=policy.reference_policy,config=conf,track_label=track["semantic_label"],reference_fallback=False)
        decision=_selection_contract(t["track_id"],t["uid"],d)
        assert ReferenceDecision.from_dict(decision.to_dict())==decision
        j=FRAMES[slot]
        assert d.preferred_frame_index==j,(s,slot,j,d.preferred_frame_index)
        f=seq["frames"][j]; m=obs[j]["raw_mask"]
        assert obs[j]["mask_pixel_count"]>0
        check(Path(f["rgb_path"]),f["sha256"])
        path=D/f"input_{slot:02d}.npy"
        pts=xyz[j].reshape(-1,3)[lut]
        if dry:
            from io import BytesIO
            buf=BytesIO();np.save(buf,pts,allow_pickle=False)
            digest=hashlib.sha256(buf.getvalue()).hexdigest()
        else:
            with path.open("xb") as stream:np.save(stream,pts,allow_pickle=False)
            digest=sha(path)
        job=dict(idx=j,seed=0,frame_id=f["frame_id"],rgb_path=f["rgb_path"],rgb_sha256=f["sha256"],
                 mask_path=t["root"]+"/"+m["path"],mask_sha256=m["sha256"],pointmap_path=str(path.relative_to(B)),pointmap_sha256=digest)
        output.append(dict(t,jobs=[job],kind="native",preferred=j,eligible=len(d.ordered_eligible_frame_ids),support=support,decision=decision.to_dict()))
        print(s,slot,j,len(support),flush=True)
    return output

def prepare():
    assert not (D/"plan.json").exists()
    with ProcessPoolExecutor(3) as pool:
        rows=[r for group in pool.map(scene,sorted(native["scenes"])) for r in group]
    rows.sort(key=lambda r:r["index"])
    assert len(rows)==16 and sum(len(t["support"]) for t in rows)==1944
    write(D/"plan.json",rows)
    write(D/"selection.json",dict(script=sha(Path(__file__)),native=prep["src"],wheel=sha(wheel),preparation=sha(P/"preparation.json"),
          input_plan=sha(G/"plan.json"),plan=sha(D/"plan.json"),frames=FRAMES,seed=0))
    for name,h in [("launch.sh","edeb0571cee23d8909b10723c707cd08fe33d226eefdd7c22dd83baf7bbeb5c4"),
                   ("complete.py","04877403748d196cb3ac14e68c0bbcf0d4b81b9c2a3da80cb28b54f960b4ef13")]:
        p=check(A/"goal19_20261215/selection"/name,h)
        text=p.read_text().replace('V="$R/../goal19_20261215/selection"','V="$PWD"').replace("root/'goal13_","Path('"+str(A)+"')/'goal13_")
        with (D/name).open("x") as f:f.write(text)

def verify():
    sel=read(D/"selection.json")
    assert sel["script"]==sha(Path(__file__)) and sel["native"]==prep["src"] and sel["input_plan"]==sha(G/"plan.json")
    rows=read(check(D/"plan.json",sel["plan"]))
    for i,t in enumerate(rows):
        assert t["index"]==i and FRAMES[i]==t["preferred"] and t["slot"]==i%8+2
        batch=D/("batch"+str(t["slot"]))
        assert batch.with_suffix(".status").read_text().strip()=="0"
        rec=batch/f"{i//8:02d}.json"
        q=read(rec)
        assert q["plan_sha"]==sel["plan"] and (q["index"],q["scene"],q["track_uid"],q["idx"],q["random_seed"])==(i,t["scene"],t["uid"],FRAMES[i],0)
        assert q["checkpoint_id"]=="c2170f3ce4bb9219fe8c6ba36e1f6be87d8d077c7b530f693e32360cbf45ec4d"
        spec=t["jobs"][0]
        assert q["actual_reference_frame"]==spec["frame_id"]
        for k in ("mask","rgb","pointmap"):
            check(B/spec[k+"_path"],spec[k+"_sha256"])
            assert q["input"][k+"_sha256"]==spec[k+"_sha256"]
        check(batch/q["mesh"],q["sha256"])
        t.update(record=str(rec.relative_to(B)),record_sha=sha(rec),mesh=q["sha256"],plan_sha=sel["plan"])
    assert len(rows)==16
    dest=B/"goal19_20261215/rebuild"
    dest.mkdir(exist_ok=True)
    write(dest/"verified.json",dict(source=sha(D/"selection.json"),wheel=sha(wheel),script=sha(Path(__file__)),native=prep["src"],rerun=list(range(16)),rows=rows))
    print("verified",len(rows),sha(dest/"verified.json"))

if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="verify":verify()
    elif sys.argv[1]=="regression":
        old=read(A/"goal19_20261215/rebuild/verified.json")["rows"]
        for s in sys.argv[2:]:
            for t in scene(s,dry=True):
                r=old[t["index"]]
                for k in ("preferred","decision","support"):
                    assert t[k]==r[k],(s,k)
                assert t["jobs"][0]["pointmap_sha256"]==r["jobs"][0]["pointmap_sha256"]
        print("matched",sys.argv[2:])
    else:raise ValueError(sys.argv[1])
