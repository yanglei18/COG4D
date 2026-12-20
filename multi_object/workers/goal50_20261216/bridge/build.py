"""Reconstruct the track-specific G26/G28/G35 shape inputs from one trial."""
from pathlib import Path
import json
import re
import sys

import numpy as np

home = Path(__file__).resolve().parent
sys.path.insert(0, str(home.parent/"lineage"))
import downstream as ds
from downstream import data, goal, put, read, run, sha, wheel

B = ds.B = Path(sys.argv[1]).resolve(strict=True)
assert B.name in ("r1","r2","r3") and B.parent==home.parent
ds.archive = home.parents[1]
ds.local = (ds.archive/"cog4d_goal50_20261216").exists()
ds.program_pins = json.loads((home/"programs.json").read_bytes())
edges=json.loads((home.parent/"lineage/edges.json").read_bytes())
slots=(1,2,9,13,15)
g15=goal(15)
g19=goal(19)
g28=goal(28)/"shape"
g35=goal(35)/"shape"
V=goal(2)/"visible"
S=goal(8)/"geometry/samples"
R=goal(26)/"raw"
K=goal(26)/"history"
history={(r["s"],r["u"]):r for r in read("history.json")["rows"]}
assert len(history)==16
for r in history.values():
    if "i" not in r:
        r["i"]=r["index"]
    if r["i"] in (1,2) and "factor" not in r:
        r["factor"]=r["depth_ratio"]


def identity(i):
    return edges[i]["scene"],edges[i]["uid"]


def emit(rel):
    script=ds.source(rel)
    if rel == g15/"center/inputs.py":
        script=script.split("index=read(")[0]+"""
tracks={};meshes={}
for r in read(B/'history.json')['rows']:
    if 'i' not in r:r['i']=r['index']
    if r['i'] not in (1,2):continue
    if 'factor' not in r:r['factor']=r['depth_ratio']
    k=r['s'],r['u']
    tracks[k]=dict(poses={str(int(i)):q for i,q in r['poses'].items()},
                   scale=r['scale'],depth_ratio=r['factor'],label=r['u'])
    meshes[k]=check(B/r['path'],r['mesh'])
assert len(tracks)==2
"""
    if rel.name=="solve15.py":
        script=re.sub("^digests=.*$", "digests={s:sha(V/(s+'.json')) for s,u in tracks}",script,flags=re.M)
        script=script.replace("assert len(rows)==16 and sum(r['n']for r in rows)==1942",
                              "assert len(rows)==2 and all(r['n']==len(tracks[r['s'],r['u']]['poses']) for r in rows)")
    if rel.name=="inspect27.py":
        script=script.replace("goal26_20261215/shapes/registered.json","goal26_20261215/history/registered.json")
    if rel.name=="edge.py":
        script=script.replace("path=checked(Path(photo['rgb_path']),photo['sha256'])",
                              "path=checked(B/'round3/runs'/series['multi_obj']['run']/'run/inputs'/photo['rgb_path'],photo['sha256'])")
    if rel==g28/"independent.py":
        script=script.replace("        t['d']=t['size']", "        if r['u']!='track_c97df880d0eafc548cb6':continue\n        t['d']=t['size']")
    for old,new in {
        "bd7ffa76":g15/"center/inputs.py", "4f1feb69":g15/"center/pred.json",
        "70a492ca":g15/"axes/lock.json", "668cc18c":g15/"temporal/lock.json",
        "d9cfd82e":S/"inputs.json","a0b44407":R/"registered.json",
        "c84c0f5d":K/"registered.json","229226e4":Path("round3/seven.json"),
        "47ab0b1e":g28/"geometry.json","28af8234":g28/"independent.json",
        "d67d748f":g19/"depth/independent.json","81d8666d":g35/"inputs/inputs.json"
    }.items():
        pattern=old+"[a-f0-9]{56}"
        if re.search(pattern,script):
            script=re.sub(pattern,sha(data(new)),script)
    compile(script,str(rel),"exec")
    put(B/rel,script)


def historical_branch():
    for rel in (g15/"center/inputs.py",g15/"center/run.py",g15/"axes/solve.py",
                g15/"temporal/propose.py",goal(21)/"transfer/solve15.py"):
        emit(rel)
        if rel.name!="inputs.py":
            run(rel)
    groups=[read(p)["rows"] for p in (g15/"center/pred.json",g15/"axes/lock.json",
            g15/"temporal/lock.json",goal(21)/"transfer/lock.json")]
    out=[]
    for r,a,l,n in zip(*groups,strict=True):
        s,u=r["s"],r["u"]
        t=history[s,u]
        assert t["i"] in (1,2) and t["mesh"]==r["mesh"]==a["mesh"]==l["mesh"]==n["mesh"]
        poses=r["poses"]["irls"]|a["delta"]|l["joint"]
        for f,q in n["poses"].items():
            assert poses[f]==q["base"]
            poses[f]=q["neighbor"]
        v=V/s/(u+".npz")
        h=read(V/(s+".json"))["tracks"][u]["cache"]
        data(v,h)
        out.append(dict(s=s,u=u,mesh=t["path"],hash=t["mesh"],scale=t["scale"],factor=t["factor"],
                        poses=poses,visible=str(v),cache=h,models=skip(t["i"])))
    put(B/K/"registered.json",dict(rows=out))


def skip(i):
    return {str(j):dict(frame=j) for j in edges[i]["skip"]}


def raw_branch():
    rows=[]
    independent=[]
    geo=goal(18)/"depth"
    for i in slots:
        s,u=identity(i)
        d=read(g19/f"fit/pred_fresh{i}.json")
        assert (s,u,i)==(d["s"],d["u"],d["slot"])
        data(d["path"],d["mesh"])
        q=d["poses"]["joint"]
        scale,={p["scale"] for p in q.values()}
        assert q.keys()==d["poses"]["framewise"].keys()
        z_path=R/f"{s}_{u}.npz"
        obs={}
        with np.load(data(geo/(s+".npz"),read(geo/"lock.json")["scenes"][s]["hash"])) as cameras:
            X=cameras["X"]
        with np.load(data(g19/f"fit/points_fresh{i}.npz",d["points"])) as points:
            for name in points.files:
                obs["T"+name]=X[int(name)]
                obs["x"+name]=points[name][:,3:]
        (B/R).mkdir(parents=True,exist_ok=True)
        if not (B/z_path).exists():
            with (B/z_path).open("xb") as stream:
                np.savez(stream,**obs)
        with np.load(data(z_path)) as z:
            assert set(obs)==set(z) and all(np.array_equal(z[k],v,equal_nan=True)for k,v in obs.items())
        rows.append(dict(s=s,u=u,mesh=d["path"],hash=d["mesh"],visible=str(z_path),
                         cache=sha(data(z_path)),scale=scale,factor=d["depth"],poses=q,models=skip(i)))
        independent.append(dict(s=s,u=u,mesh=d["mesh"],poses=dict(framewise_independent=d["poses"]["framewise"])))
    put(B/R/"registered.json",dict(rows=rows))
    put(B/g19/"depth/independent.json",dict(rows=independent))


def merge():
    result=[]
    items={(t["model"],t["s"],t["u"]):t for t in read(g35/"mesh.json")["rows"]}
    for i in range(16):
        s,u=identity(i)
        t=history[s,u]
        assert t["i"]==i
        for model in (("history","bridge") if i in slots else ("history",)):
            if model=="history" and i not in (1,2):
                p,h=t["path"],t["mesh"]
            elif model=="bridge" and i==9:
                m,=(r for r in read(g28/"replay.json")["rows"]if (r["s"],r["u"])==(s,u))
                v=m["arms"]["independent_front"]
                assert v["eligible"]
                p,h=str(g28/v["file"]),v["hash"]
            else:
                r=items[model,s,u]
                if not r["changed"]:
                    raise ValueError(f"G35 proposal unavailable: {model} {i} {r['reason']}")
                p,h=str(g35/r["file"]),r["hash"]
            data(p,h)
            result.append(dict(i=i,s=s,u=u,model=model,path=p,mesh=h))
    assert len(result)==21
    put(B/g35/"refit.json",dict(seed=0,rows=result,history=sha(data("history.json")),
                               mesh=sha(data(g35/"mesh.json")),edge=sha(data(g28/"replay.json"))))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    wheel(goal(14)/"package/release","14146d413f4f6adc306220ca8f8ef8c4c44f7001ebe659d14acd18459182e2bf",False)
    wheel(g15/"package/final","bb0fb6d38d114e25edbfe0e9f06f0d242159784f7c4347a366239d3167b7f907",False)
    wheel(goal(21)/"package/final","02da0bb826d97f6b94a6372f1fd4089b74d51870cb3ddfd1f140fe0948acaf42",False)
    wheel(goal(26)/"release","c1f472882f7ca722ff77d0bdcf38cae87e2d19166df253225022126fdb44f69e")
    historical_branch()
    raw_branch()
    for rel in (g28/"inputs.py",g28/"edge.py",g28/"independent.py",g28/"replay.py",
                goal(27)/"shape/inspect27.py",g35/"perspective.py",g35/"capture.py",g35/"mesh.py"):
        emit(rel)
        if rel.name not in ("inspect27.py","edge.py","perspective.py"):
            run(rel)
    merge()
