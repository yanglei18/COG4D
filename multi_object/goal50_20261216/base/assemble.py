"""Materialize the prediction-only inputs actually consumed by G07–G10."""
from pathlib import Path
import json,sys,tarfile,io,hashlib
import numpy as np

B=Path.cwd()
A=Path("/opt/cog4d")
F=B/"goal06_20261215"
G=B/"goal07_20261215"
H=B/"goal08_20261215"
J=B/"goal09_20261215"
P=F/"refit/records"
Q=B/"goal04_20261215/final/separate"
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def check(p,h):
    assert sha(p)==h,p
    return p
def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x") as f:json.dump(data,f,indent=1,allow_nan=False)
def g06():
    choices=read(F/"shape/projection/choice.json")["tracks"]
    updates={(t["scene"],t["uid"]):(tag,t) for tag,t in choices.items()}
    frozen=F/"depth/frozen.json"
    factors=read(frozen)["scenes"]
    wheel=next((A/F.name/"depth").glob("*.whl"))
    bundle=dict(wheel=sha(wheel),method="G06_depth",scenes={},files={},parent=sha(Q/"index.json"))
    j=G/"joint"
    joint=dict(script=sha(j/"freeze.py"),depth=sha(frozen),scenes={},scope="only proposals absent after G04")
    registry=read(B/"round3/seven.json")["scenes"]
    for s,entry in sorted(read(Q/"index.json")["scenes"].items()):
        src=read(check(Q/entry["file"],entry["sha256"]))
        raw=B/"round3/runs"/registry[s]["run"]/"run"
        geo=read(check(raw/"geometry_manifest.json",registry[s]["geometry_manifest"]))["frames"]
        mask=B/"base"/("mask_"+s)/"mask/proposals.json"
        for u,t in sorted(src["tracks"].items()):
            factor=factors[s]["tracks"][u]["factor"]
            def shift(i,v):
                o=np.array(geo[int(i)]["t_world_from_camera"])[:3,3]
                return (o+factor*(np.array(v)-o)).tolist() if factor!=1 else v
            t["scale"]*=factor;t["depth_ratio"]=factor
            for i,p in t["poses"].items():p["translation"]=shift(i,p["translation"])
            if (s,u) in updates:
                tag,item=updates[s,u]
                sel=item["gate"]["selected"]
                if sel!="base":
                    asset=check(F/"shape/projection"/tag/(sel+".ply"),item["details"][sel]["mesh"])
                    t.update(asset=str(asset.relative_to(B)),mesh_sha256=sha(asset))
            check(B/t["asset"],t["mesh_sha256"])
            bundle["files"][t["mesh"]]=t["mesh_sha256"]
            extra={}
            if mask.exists() and u in read(mask)["tracks"]:
                m=read(mask)["tracks"][u]
                for i,v in m["poses"].items():
                    if str(int(i)) in t["poses"]:continue
                    extra[f"{int(i):05d}"]=dict(rotation=v["rotation"],translation=shift(i,v["translation"]),scale=m["scale"]*factor)
            joint["scenes"].setdefault(s,{})[u]=dict(sha=m["mesh_sha256"] if extra else t["mesh_sha256"],factor=factor,
                 extra=sorted(extra),maskhash=sha(mask) if extra else None,poses=dict(framewise=extra,joint=extra))
        path=P/"final"/entry["file"]
        save(path,dict(tracks=dict(sorted(src["tracks"].items()))))
        bundle["scenes"][s]=dict(file=entry["file"],sha256=sha(path))
    save(j/"locked.json",joint)
    bundle["joint"]=sha(j/"locked.json")
    save(P/"bundle.json",bundle)

def g07():
    # Add the G08 evidence digest before the consumers read their parent.
    p=G/"geometry/combined/lock.json"
    x=read(p)
    assert [(r["s"],sorted(r["added"]))for r in x["rows"] if r["added"]]==[("multi_obj",["77","78"])]
    assert "samples" not in x
    x["samples"]=sha(H/"geometry/samples/inputs.json")
    save(p.with_suffix(".tmp"),x)
    p.with_suffix(".tmp").replace(p)

def g08():
    sys.path.insert(0,str(H/"geometry"))
    import source8
    folder=H/"geometry/balanced"
    files={}
    for row in read(folder/"lock.json")["rows"]:
        t=source8.scenes[row["s"]][row["u"]]
        assert row["mesh"]==t["mesh_sha256"]
        files[t["mesh"]]=row.get("sha256",row["mesh"])
    save(H/"package/balanced/bundle.json",dict(files=files,lock=sha(folder/"lock.json")))

def g09():
    sys.path.insert(0,str(J/"shape"))
    import shape
    folder=J/"shape/anchor"
    lock=folder/"lock.json"
    for r in read(lock)["rows"]:
        s,u=r["s"],r["u"]
        t=shape.scenes[s][u]
        assert r["mesh"]==t["mesh_sha256"] and r["scale"]==t["scale"]
        if "posefile" in r:t["poses"]=read(check(folder/r["posefile"],r["posehash"]))
        file=check(shape.source[s,u],t["mesh_sha256"])
        t["asset"]=str(file.relative_to(B))
    dest=J/"package/anchor"
    dest.mkdir(exist_ok=True,parents=True)
    tar=dest/"COG4D-G09-MultiObject.tar.gz"
    bundle=dict(lock=sha(lock),files={},scenes={},scope="pose records with trial-local mesh references")
    with tarfile.open(tar,"x:gz")as out:
        for s,tracks in shape.scenes.items():
            data=json.dumps(dict(tracks=tracks),allow_nan=False).encode()
            file=s+"/poses.json"
            info=tarfile.TarInfo("final/"+file);info.size=len(data)
            out.addfile(info,io.BytesIO(data))
            bundle["scenes"][s]=dict(file=file,sha256=hashlib.sha256(data).hexdigest())
            for u,t in tracks.items():bundle["files"][t["mesh"]]=t["mesh_sha256"]
    bundle["archive"]=sha(tar)
    save(dest/"bundle.json",bundle)
    rows=[]
    for rec in read(B/"goal14_20261215/completion/plan.json"):
        s,u=rec["scene"],rec["uid"]
        t=shape.scenes[s][u]
        rows.append(dict(s=s,u=u,path=t["asset"],mesh=t["mesh_sha256"],label=t["label"],scale=t["scale"],
                         poses=t["poses"],depth_ratio=t["depth_ratio"],index=rec["index"]))
    assert len(rows)==16 and sum(len(r["poses"])for r in rows)==1942
    save(B/"g09.json",dict(rows=rows,script=sha(Path(__file__)),lock=sha(lock)))
    print("G09 16 tracks, 1942 poses",sha(B/"g09.json"))
if __name__=="__main__":
    {"g06":g06,"g07":g07,"g08":g08,"g09":g09}[sys.argv[1]]()
