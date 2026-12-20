"""Adapt the frozen G41–43 operators to one isolated G50 prediction tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, value):
    import tempfile
    if not path.resolve().is_relative_to(B):
        raise ValueError(f"external output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, indent=2)
    if path.exists():
        if path.read_text() != value:
            raise ValueError(f"refusing to overwrite {path}")
        return
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent) as f:
        f.write(value)
        f.flush()
        try:
            os.link(f.name,path)
        except FileExistsError:
            if path.read_text()!=value:
                raise


def goal(i):
    return Path(f"goal{i:02d}_202612{15 if i < 34 else 16}")


def source(rel):
    p = archive / (("cog4d_" if local else "") + str(rel))
    if rel == goal(48)/"handle/frame.py":
        p = home/"frame.py"
    if sha(p) != program_pins[str(rel)]:
        raise ValueError(f"source changed: {p}")
    return p.read_text()


def data(rel, digest=None):
    p = (B / rel).resolve(strict=True)
    if not p.is_relative_to(B):
        raise ValueError(f"external prediction: {p}")
    if digest and sha(p) != digest:
        raise ValueError(f"hash mismatch: {p}")
    return p


def read(rel, digest=None):
    return json.loads(data(rel, digest).read_bytes())


def inputs(i, anchor=False):
    proof = read(H/"verified.json")
    t = proof["rows"][i]
    item = read(goal(19 if args.stage.startswith("raw-") else 36)/"fit/anchors.json" if anchor else W/"plan.json")["rows"][i]
    key = t["scene"], t["uid"]
    assert (t["index"], *key) == (item["i"], item["s"], item["u"]) == (i, edges[i]["scene"], edges[i]["uid"])
    record = data(t["record"], t["record_sha"])
    job = read(record)
    assert (job["scene"], job["track_uid"], job["idx"], job["random_seed"]) == (*key, t["preferred"], 0)
    data(record.parent/job["mesh"], job["sha256"])
    assert job["sha256"] == t["mesh"]
    raw = data(t["root"])
    assert raw.is_relative_to(B/"round3/runs") or (i == 12 and raw == B/"round5/shape/bottle/run")
    data(raw/"track_manifest.json", t["tracks_sha"])
    data(raw/"completion_manifest.json")
    data(raw/"geometry_manifest.json")
    native = read(N/"lock.json", proof["native"])["scenes"][key[0]]
    data(raw/"inputs/sequence_manifest.json", native["manifest"])
    pr = read(P/"preparation.json")
    assert pr["src"] == proof["native"]
    for p in (P/"idx.npy", P/(key[0]+".npy"), N/(key[0]+".npz")):
        data(p)
    if anchor:
        data(item["path"], item["mesh"])
        return
    data(W/item["file"], item["mesh"])
    edge, = (e for e in read(E/"lock.json")["rows"] if (e["s"], e["u"]) == key)
    assert edge["src"] == item["mesh"] and ("file" in edge) == (i == 9)
    if "file" in edge:
        data(E/edge["file"], edge["mesh"])
    if i == 10:
        vessel = goal(42)/"vessel"
        return dict(slot=i, prior=item["mesh"], path="vessel/updated.ply",
                    mesh=sha(data(vessel/"updated.ply")), method="G42_vessel",
                    evidence="vessel/manifest.json", receipt=sha(data(vessel/"manifest.json")))


def projected(rel, anchor=False):
    """Keep numerical operators unchanged. Replace obsolete comparison-only inputs."""
    s = source(rel)
    if rel == H/"paired.py":
        s = s.split("def solve_one(")[0]
        s = re.sub(r"^PROOF_SHA = .*?$", "", s, flags=re.M)
    if rel == F/"shared.py":
        s = s.split("solved=read(")[0] + """
plans=read(H/'verified.json')['rows']
solved=dict(configs=read(D/'configs.json'),proof=sha(H/'verified.json'),script=sha(H/'paired.py'),
            rows=[dict(s=t['scene'],u=t['uid'],mesh=t['mesh']) for t in plans])
def header(path):
    return dict(formal=False,seed=0,script=sha(Path(path)),environment=[platform.python_version(),np.__version__],
                common=sha(Path(__file__)),proof=solved['proof'],configs=sha(D/'configs.json'))
"""
        s = s.replace("    with f.open('rb')", "    assert f.resolve().is_relative_to(B),f\n    with f.open('rb')")
    if rel == F/"held.py":
        s = s.split("if __name__")[0]
    if rel == F/"dense.py":
        s = s.split("def rigid(")[0]
        s = s[:s.index("sys.path.insert(0,str(U))")] + s[s.index("model=read("):]
    if rel.name in ("held.py", "post.py"):
        s = re.sub(r"^prior=read\(.*$|^        a=prior\[.*$", "", s, flags=re.M)
    if rel.name == "post.py":
        s = s.split("if __name__")[0]
        s = s[:s.index("source=E/")] + s[s.index("RigidTrack="):]
        s = s[:s.index("base=read(")] + """
model=read(B/'goal06_20261215/depth/frozen.json')
steps=dict(rows=[dict(s=t['scene'],u=t['uid'],factor=model['scenes'][t['scene']]['tracks'][t['uid']]['factor']) for t in plans])
base=dict(rows=[None]*len(plans))
""" + s[s.index("def active("):]
    if rel.name == "solve.py":
        s = s.replace("    previous=read(H/r['folder']/'report.json',r['report'])", "    raw=B/t['root']")
        s = s[:s.index("    assert a['cache']!=")] + """
    assert a['preparation']==sha(B/'goal17_20261215/rebuild/preparation.json')
    assert a['source_pi3']==read(N/'lock.json')['scenes'][s]['hash']
    assert a['src']==[sha(raw/name)for name in ['geometry_manifest.json','track_manifest.json','completion_manifest.json','inputs/sequence_manifest.json']]
""" + s[s.index("    assert a['timing']"):]
    if rel.name == "match.py":
        s = s.replace(" assert sha(p)==h,p", " assert p.resolve().is_relative_to(B) and sha(p)==h,p")
        s = s.replace("check(Path(f['rgb_path']),f['sha256'])", "rgb(f)")
        s = s.replace("sequence=NS(", """def rgb(f):
 p=r/'inputs'/f['rgb_path']
 assert sha(p)==f['sha256']
 return p
sequence=NS(""")
    if rel.name == "go.sh":
        s = re.sub(r'^V=.*$', 'V=$(pwd -P)', s, flags=re.M)
        s = s.replace("$R/../goal19_", "$V/../../goal19_")
    if anchor:
        if rel.name == "match.py":
            s = s[:s.index("W=B/'goal37")] + """
manifest=receipt=check(B/'goal36_20261216/fit/anchors.json','ANCHOR_SHA')
updated=read(manifest)['rows'][slot]
assert (updated['s'],updated['u'],updated['i'])==(s,uid,slot)
""" + s[s.index("base_path=check("):]
            s = s.replace("G38_rematch","G36_anchor")
            s = s.replace("package=B/'goal19_20261215/package/recovery'", """package=Path(cs.__file__).resolve().parents[3]
versions={'goal17_20261215/package':'8b5709797a461df43671ed88963ebee70e30f4c31a630f60eaaf88c670f860bf',
          'goal19_20261215/package':'d9dd36a3b844cadff371e4e7030709a85ac2af5e0f1cc7044526718d66580363',
          'goal19_20261215/package/recovery':'d4cc58103d57c9294f5f1cfb926aef121e02538b2ac598e0561d3e3906f57c82'}
expected=versions[str(package.relative_to(B))]
native=package.parent.name=='goal17_20261215'""")
            s = s.replace("'d4cc58103d57c9294f5f1cfb926aef121e02538b2ac598e0561d3e3906f57c82')","expected)")
            s = s.replace("load_full_config('full_pi3_area'", "load_full_config('full_pi3_recovery' if native else 'full_pi3_area'")
            s = s.replace("and not cfg.foundation.pipeline.reference_fallback","and cfg.foundation.pipeline.reference_fallback==native")
            s = s.replace("package.parents[1]/'rebuild/verified.json'","B/'goal19_20261215/rebuild/verified.json'")
        if rel.name == "go.sh":
            s=s.replace("export PYTHONPATH=$V/../../goal19_20261215/package/recovery/installed:", """pkg=goal19_20261215/package
if [[ "$V" == */goal19_20261215/* && "$3" == 2 || "$3" == 4 ]]; then pkg=goal17_20261215/package; fi
if [[ "$3" == 10 || "$3" == 11 ]]; then pkg=goal19_20261215/package/recovery; fi
export PYTHONPATH=$V/../../$pkg/installed:""")
        if rel.name == "solve.py":
            s = s[:s.index("base_path=B/")] + """
base_path=edges_path=HERE/'anchors.json'
base=read(base_path,'ANCHOR_SHA')
def run(i):
    r,t=solved['rows'][i],plans[i]
    s,u=r['s'],r['u']
    h=base['rows'][i]
    assert (h['s'],h['u'],h['i'])==(s,u,i)
    geometry=h['mesh']
""" + s[s.index("    root=M/f'm"):]
            s = s.replace("G38_rematch","G36_anchor")
            s = s.replace("assert a['wheel']==paired.WHEEL_SHA and", """pkg=B/('goal17_20261215/package' if i==4 or (i==2 and HERE.parent.name.startswith('goal19_')) else 'goal19_20261215/package/recovery' if i in (10,11) else 'goal19_20261215/package')
    assert a['wheel']==sha(next(pkg.glob('*.whl'))) and""")
    if rel in (W/"align.py",goal(37)/"shape/source.py"):
        s = s.replace(",selected,",",")
        s = s.replace("wheel=install(", "selected=read(Z/'refit.json','G35_SHA')\nwheel=install(")
    if rel == W/"align.py":
        s = s.replace("orig['script']==sha(Q.parent/'predict.py')","orig['script']==sha(Q.parent/'steps.py')")
    if rel in (W/"refit.py",W/"combine.py"):
        s = s.replace("lock,prior,plans","lock,plans")
        s = re.sub(r"^prior=read.*$|^ +a=prior\[.*$", "", s, flags=re.M)
        s = re.sub(r"fn=P/a\['file'\].*$","fn=D/f'points_fresh{i}.npz'",s,flags=re.M)
        s = s.replace("source.parent/'predict.py'","source.parent/'steps.py'")
    if rel == goal(37)/"shape/source.py":
        s = s[:s.index("history=")] + """
def entries():
    for t in st['rows']:
        if t['s']=='pan' and t['u']=='track_6c5ba3c114ac43218024':
            yield t,dict(s=t['s'],u=t['u']),True
""" + s[s.index("def observations("):]
    if rel.name == "source.py" or rel == E/"build.py":
        s = s.replace("img=cv2.imread(str(check(Path(meta['rgb_path']),meta['sha256'])))",
                      "image_path=root/'inputs'/meta['rgb_path'];assert sha_rgb(image_path)==meta['sha256'];img=cv2.imread(str(image_path))")
        s = s.replace("image=cv2.imread(str(check(Path(meta['rgb_path']),meta['sha256'])))",
                      "image_path=root/'inputs'/meta['rgb_path'];assert sha_rgb(image_path)==meta['sha256'];image=cv2.imread(str(image_path))")
        s = "import hashlib\ndef sha_rgb(p):return hashlib.sha256(p.read_bytes()).hexdigest()\n" + s
    if rel == goal(38)/"round/build.py":
        s = s.replace("    a=fit_vessel(pts)", "    if t['i']!=10:return r\n    a=fit_vessel(pts)")
    if rel == goal(41)/"pan/pan.py":
        s = s.replace("cog4d_goal","goal").replace("file=D/'registered10.ply'","file=S.parent/'swap/registered10.ply'")
        s = s.replace("from cog4d.io", "sys.path.insert(0,str(next((Path(__file__).resolve().parents[2]/'goal37_20261216/package').glob('*.whl'))))\nfrom cog4d.io")
    if rel.name == "correct.py":
        s = s.replace("return q,center", "return q,center,target").replace("y,center=warp(x)", "y,center,target=warp(x)")
        s += """
with (D/'local.json').open('x')as stream:
    json.dump(dict(origin=[*np.round(center,8),a.height/(2*rad)-round(float(np.median(rim(new)[:,2])),8)],
                   scale=float(target)),stream)
"""
    if rel == goal(42)/"vessel/build.py":
        s = s.replace("cog4d_goal","goal").replace("D/'registered10.ply'","S.parent/'swap/registered10.ply'")
        s = s.replace("origin = np.array([.04813753,.00041143,a.height/(2*rad)-.02309202])",
                      "local_frame=json.loads((D/'local.json').read_bytes())\norigin=np.array(local_frame['origin'])")
        s = s.replace("scale = .9837728344797849", "scale=local_frame['scale']")
    if rel == goal(48)/"handle/frame.py":
        s = s.replace("cog4d_goal","goal")
        s = s.replace("ori=np.array([.04813753,.00041143,a.height/(2*rad)-.02309202])",
                      "frame=json.loads((T/'goal41_20261216/pan/local.json').read_bytes())\nori=np.array(frame['origin'])")
        s = s.replace("rad*.9837728344797849","rad*frame['scale']")
    return s


def emit(rel, dest=None):
    s = projected(rel, dest is not None)
    if dest is not None:
        rel = dest
        if rel.name == "solve.py":
            s = s.replace(program_pins[str(goal(41)/"match/match.py")],sha(data(rel.parents[1]/"match/match.py")))
        if rel.parents[1]==goal(19):
            s=s.replace("G36_anchor","G19_anchor").replace("goal36_20261216/fit/anchors.json","goal19_20261215/fit/anchors.json")
            if "ANCHOR_SHA" in s:
                s=s.replace("ANCHOR_SHA",sha(data(goal(19)/"fit/anchors.json")))
    for h, path in pins.items():
        if h in s:
            s = s.replace(h, sha(data(path)))
    if rel.suffix == ".py":
        compile(s, str(rel), "exec")
    put(B/rel, s)


def wheel(rel, h, install=True):
    from zipfile import ZipFile
    src, = (archive/(("cog4d_" if local else "") + str(rel))).glob("*.whl")
    assert sha(src) == h
    target = B/rel/src.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open("xb") as f:
            f.write(src.read_bytes())
    data(target, h)
    if install:
        with ZipFile(target) as z:
            for name in z.namelist():
                path = name.split("/share/", 1)[-1] if "/share/" in name else None
                if path and path.startswith("cog4d/configs/"):
                    out = target.parent/"installed/share"/path
                elif name.startswith("cog4d/"):
                    out = target.parent/"installed"/name
                else:
                    continue
                if name.endswith("/"):
                    continue
                assert out.resolve().is_relative_to(B)
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    with out.open("xb") as f:
                        f.write(z.read(name))
                assert out.read_bytes() == z.read(name)


def run(rel, *argv, status=None):
    dest = data(rel)
    command = ["bash"] if dest.suffix == ".sh" else [sys.executable, "-B"]
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    if dest.suffix == ".py":
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([*command, dest.name, *map(str, argv)], check=True, cwd=dest.parent, env=env)
    if status:
        put(B/status, "0\n")


def resume_match(d,i):
    folder=d/f"match/m{i}a"
    status=d/f"match/m{i}a.status"
    if not (B/status).exists():
        return False
    if data(status).read_text().strip()!="0":
        raise RuntimeError(f"failed attempt retained at {status}")
    r=read(folder/"report.json")
    assert r["slot"]==i and r["seed"]==0
    assert r["script"]==sha(data(d/"match/match.py"))
    assert r["proof"]==sha(data(H/"verified.json"))
    assert r["preparation"]==sha(data(P/"preparation.json"))
    data(folder/"cache.npz",r["cache"])
    data(folder/"objects"/r["uid"]/"canonical.ply",r["mesh"])
    return True


def fit(d,i,arm):
    if arm=="solve":
        dest=d/f"fit/fresh{i}.json"
        script=d/"fit/solve.py"
        if not (B/dest).exists():
            run(script,i)
        obj=read(dest)
        assert obj["script"]==sha(data(script))
        assert obj["row"]["report"]==sha(data(d/f"match/m{i}a/report.json"))
        return
    script=d/arm/"refit.py"
    dest=d/arm/f"pred_fresh{i}.json"
    status=d/f"direct/fresh{i}.status" if arm=="direct" else None
    if not (B/dest).exists():
        run(script,i,"fresh",status=status)
    obj=read(dest)
    assert obj["source"]==sha(data(d/f"fit/fresh{i}.json"))
    assert obj["script"]==sha(data(script))
    data(d/f"fit/points_fresh{i}.npz",obj["points"])
    if status:
        assert data(status).read_text().strip()=="0"


def stage(i):
    return goal(42 if i == 10 else 41)


def setup():
    wheel(goal(17)/"package","8b5709797a461df43671ed88963ebee70e30f4c31a630f60eaaf88c670f860bf")
    wheel(goal(19)/"package","d9dd36a3b844cadff371e4e7030709a85ac2af5e0f1cc7044526718d66580363")
    wheel(goal(19)/"package/recovery", "d4cc58103d57c9294f5f1cfb926aef121e02538b2ac598e0561d3e3906f57c82")
    wheel(goal(35)/"shape", "2c0584e99babb7e05cfe985b15c96359fe66b859d36734f9c2b1d60f7574e569")
    wheel(goal(37)/"package", "ade43f9321ead6b4c4154d2a7788bf3d2919638d61b7ada2ddc7592083c87df3", False)
    put(B/F/"configs.json", json.loads(source(H/"solved.json"))["configs"])
    emit(H/"paired.py")
    emit(F/"shared.py")


def anchors(raw=False):
    rows = []
    choices = read(H/"verified.json")["rows"]
    updated = [] if raw else read(goal(35)/"shape/refit.json")["rows"]
    for i,t in enumerate(choices):
        s,u = t["scene"],t["uid"]
        if not raw and i in (1,2,9,13,15):
            candidate, = (r for r in updated if (r["s"],r["u"],r["model"])==(s,u,"bridge"))
            asset, digest, method = candidate["path"], candidate["mesh"], "G28" if i==9 else "G35"
        else:
            job = read(t["record"], t["record_sha"])
            asset = str(Path(t["record"]).parent/job["mesh"])
            digest,method = job["sha256"],"G19"
        p = data(asset,digest)
        rows.append(dict(s=s,u=u,i=i,path=str(p.relative_to(B)),mesh=digest,source=method))
    assert len(rows)==16
    put(B/goal(19 if raw else 36)/"fit/anchors.json",dict(rows=rows))


def swap():
    # G26 uses the union of G14 and G19 frame choices, except for the G17-only slot.
    g14=read(goal(14)/"completion/plan.json")
    exclude=[]
    for i, (a,t) in enumerate(zip(g14, read(H/"verified.json")["rows"], strict=True)):
        assert (i,t["scene"],t["uid"]) == (a["index"],a["scene"],a["uid"])
        skip = {a["baseline"],a["proposal"]}
        if i!=2:
            skip.add(t["preferred"])
        assert sorted(skip)==edges[i]["skip"]
        exclude.append(dict(s=t["scene"],u=t["uid"],models={str(j):dict(frame=j) for j in sorted(skip)}))
    put(B/goal(26)/"shapes/registered.json",dict(frame_indices_only=True,rows=exclude))
    put(B/goal(36)/"stages/steps.py", (home/"steps.py").read_text())
    run(goal(36)/"stages/steps.py")
    for file in ("align.py","refit.py","combine.py"):
        emit(W/file)
        run(W/file)
    for rel in [goal(37)/"shape/source.py",goal(37)/"shape/rim.py",goal(37)/"shape/extract.py",
                goal(38)/"shape/inputs.py",E/"build.py",goal(38)/"round/rounded.py",
                goal(38)/"round/build.py",goal(41)/"pan/pan.py",goal(41)/"pan/correct.py",
                goal(42)/"vessel/build.py",goal(48)/"handle/frame.py"]:
        emit(rel)
        if rel.name in ("extract.py","inputs.py","build.py","correct.py","frame.py"):
            run(rel)


def finish():
    import shutil
    wheel(goal(46)/"release","74d3d20b1f73197107b8013c249f868b933c74bf690c3984152f50210c1da262",False)
    for rel,h in [
        (goal(48)/"candidate/silhouette_center.py","8d44ec67298dd420ddc30997007aede670da9c9684addb2b459afb30cc22a931"),
        (goal(44)/"synthetic/render.cpp","4ef81bdfb6e8b675416f764b0794040584e72a4ccc5b4a99f986938868ad0348"),
        (goal(46)/"shape/draw.so",(archive/goal(46)/"shape/draw.sha256").read_text().strip())]:
        assert sha(archive/rel)==h
        (B/rel).parent.mkdir(parents=True,exist_ok=True)
        if not (B/rel).exists():
            with (B/rel).open("xb") as f, (archive/rel).open("rb") as src:
                shutil.copyfileobj(src,f)
        data(rel,h)
    rows=[]
    for i,p in enumerate(read(L/"inputs.json")):
        d=read(stage(i)/f"direct/pred_fresh{i}.json",p["pred"])
        data(d["path"],d["mesh"])
        rows.append(dict(i=i,s=d["s"],u=d["u"],path=d["path"],src=d["mesh"]))
    put(B/goal(46)/"shape/lock.json",dict(post=sha(data(A/"post.json")),rows=rows))
    def replay(mode, output):
        env=dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result=subprocess.check_output([sys.executable,"-B",home/"replay.py",B,mode],env=env)
        obj=json.loads(result)
        assert len(obj["rows"])==16
        put(B/output,result.decode())
    replay("uniform",goal(46)/"temporal/simple.json")
    for file in (goal(39)/"slab/profile.py",goal(38)/"shape/outline.py",goal(46)/"shape/field.py",
                 goal(46)/"shape/feed.py",goal(47)/"mesh/lock.py",goal(48)/"shape/measure.py",
                 goal(48)/"shape/build.py",goal(48)/"handle/build.py",goal(48)/"guided/box_consensus.py",goal(48)/"guided/build.py"):
        emit(file)
        if file.name in ("lock.py","measure.py","build.py"):
            run(file)
    replay("assemble",Path("fixed_R.json"))
    print("fixed_R",sha(data("fixed_R.json")))


def path():
    items = []
    for i in range(16):
        d = stage(i)
        items.append(dict(i=i, solve=sha(data(d/f"fit/fresh{i}.json")),
                          pred=sha(data(d/f"direct/pred_fresh{i}.json"))))
    put(B/L/"inputs.json", items)
    for rel in [L/"prepare.py", A/"run.py", A/"compose.py"]:
        if rel == A/"run.py":
            emit(A/"choice.py")
        if rel == A/"compose.py":
            emit(goal(42)/"direct/post.py")
        emit(rel)
        run(rel, status=A/"run.status" if rel == A/"run.py" else None)
    post = read(A/"post.json")
    count = sum(len(r["poses"]) for s, h in post["files"].items()
                for r in read(A/f"post_{s}.json", h)["rows"])
    print("G43 poses", count, flush=True)
    assert count == 1944


def main():
    if args.stage == "check-code":
        for name in scripts:
            rel = Path(name)
            text = projected(rel)
            if rel.suffix == ".py":
                compile(text, name, "exec")
            else:
                subprocess.run(["bash", "-n"], input=text, text=True, check=True)
        print("Validated", len(scripts), "script templates")
        return
    assert B.name in ("r1", "r2", "r3") and B.parent == home.parent
    if args.stage == "setup":
        return setup()
    if args.stage == "path":
        return path()
    if args.stage == "swap":
        return swap()
    if args.stage == "finish":
        return finish()
    raw = args.stage.startswith("raw-")
    anchor = args.stage.startswith("anchor") or raw
    if anchor:
        anchors(raw)
    if not args.slot and args.stage != "check":
        parser.error("explicit --slot required")
    for i in args.slot or range(16):
        change = inputs(i, anchor)
        d = goal(19 if raw else 36) if anchor else stage(i)
        if args.stage in ("match", "anchor-match","raw-match"):
            if args.gpu is None:
                parser.error("explicit --gpu required")
            if change:
                put(B/d/"match/change10.json", change)
            for rel in ("match/match.py","match/go.sh"):
                if anchor:
                    emit(goal(41)/rel,d/rel)
                else:
                    emit(d/rel)
            if not resume_match(d,i):
                run(d/"match/go.sh", f"m{i}a", args.gpu, i)
        if args.stage in ("direct","anchor-fit","raw-fit"):
            for rel in (F/"held.py", F/"dense.py"):
                emit(rel)
            for rel in ("fit/solve.py","fit/refit.py"):
                if anchor:
                    emit(goal(41)/rel,d/rel)
                else:
                    emit(d/rel)
            assert resume_match(d,i)
            fit(d,i,"solve")
            fit(d,i,"fit")
            if not anchor:
                emit(d/"direct/refit.py")
                fit(d,i,"direct")
        print(args.stage, i, "ok", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["check-code", "setup","raw-match","raw-fit", "anchor-match", "anchor-fit", "swap", "check", "match", "direct", "path", "finish"])
    parser.add_argument("--slot", type=int, nargs="+", choices=range(16))
    parser.add_argument("--gpu", type=int, choices=range(10))
    args = parser.parse_args()
    if not __debug__:
        parser.error("requires assertions")
    home = Path(__file__).resolve().parent
    archive = home.parents[1]
    B = args.root.resolve(strict=True)
    local = (archive/"cog4d_goal50_20261216").is_dir()
    H, F = goal(19)/"rebuild", goal(36)/"fit"
    W, E = goal(37)/"swap", goal(38)/"edges"
    P, N = goal(17)/"rebuild", goal(10)/"match/native"
    L, A = goal(43)/"lift", goal(43)/"path"
    edges = json.loads((home/"edges.json").read_bytes())
    program_pins = json.loads((home/"programs.json").read_bytes())
    scripts = [p for p in program_pins if not p.endswith(".json")]
    pins = {h: Path(p) for p, h in program_pins.items() if p.endswith(".py")}
    pins.update({
        "ANCHOR_SHA": F/"anchors.json",
        "G35_SHA": goal(35)/"shape/refit.json",
        "ddc13d4e5e0e6084cdb008bce8150bd8bdc62b056af9255f0412d6fce091111d": goal(36)/"stages/steps.json",
        "0f49ceea03d60c9a84110f89269ea75b6f8346c73327f0bc2b0eec271aeec816": W/"refit.json",
        "87f50f5e55dd31e7990defd61c3d79886f7cb5e8066af4ab2a7b7684a3f01d2f": W/"combined.json",
        "c84c0f5dd8a870bb993a20ac0a2101e169fc0e53d7716cf5292c2acf7c6cb84e": goal(26)/"shapes/registered.json",
        "c95713711bbece3e63461b4e8a16a95c6712319912ebd6f4486ef2095a429d4a": goal(37)/"shape/measurement.json",
        "f0b5c513d6b77c0b02a8b4eed452cd59934a57890ef942e900e11cfd4c59f706": goal(41)/"pan/circle10.ply",
        "dca1bc4bed70a6efd69532bcffd6380e747a555caa4a1401e1f1a738fc9005be": goal(42)/"vessel/manifest.json",
        "8c0c80dd6d9a05cd0deb7753d6ec0806dcb4bfe1bc9c6578c66b26547f860d8e": L/"inputs.json",
        "0b357209253830ce43355ab2b50ac9635a3f332f7b682172dba2691417bcd144": A/"post.json",
        "ed80616e44c34a690ed42610f4470f60f9befdc7cbbc65b60f6fe56b533816f9": goal(14)/"completion/plan.json",
        "ca0c60c482e88b6682eced810718114b3187cc926379444eb20a0f70075b401d": goal(46)/"shape/lock.json",
        "c2fbd99995437a4b2c257f1e62cda938d656fe3b6f108b892636d1e0e07edb7a": goal(46)/"temporal/simple.json",
        "db7569d0d3ce66e0d4624436699b4ccba452138e317fe7c4297492ce288e3e09": goal(47)/"mesh/lock.json",
        "672565cc9a610879ade9bf7b0d67ddd2562a20b4db9ed4513bc54e3da85b8341": goal(48)/"handle/frame.json",
        "a7e850850066aee89703c087905f6a4b8950f82b82ceb16c8c3c21a8613717e7": goal(48)/"shape/lock.json",
        "316ebbf7d4b92db1422942a9c1e8965739eaf65b6cfa4ab53578b469264898c1": goal(48)/"handle/lock.json",
        "64a6102c748a7a8f2da17113d3789ce72ec08d445992a599447cf88ae585b046": goal(8)/"geometry/samples/pan_track_6c5ba3c114ac43218024.npz",
        "36ddfb7d0dd7f31913804b9e26757e960e49089b40b10a7401783c21244b32fd": H/"verified.json",
        "d97995b07951978e3e1dd7345cff12d83a9a104e65c2c0c2542b8405b2b1c0ec": W/"plan.json",
        "1d8cb74e504271bbf1e0f080e85eb42c0b95049fb2b17e911849739b6e62a34b": E/"lock.json",
        "02ef2a9a41af4bd3f3322cbeb88a0224b09df93d5720847f67e10e6651243f08": P/"preparation.json",
        "7c37b9033c9081fbc83710bbf158b9b11750766ac02b3911c8d57e451c14ca32": goal(18)/"depth/lock.json",
        "51d2204a6a91ce345653dff37d4b7daa3f8a2b7de2dd29d67d45d5db33581712": goal(6)/"depth/frozen.json",
        "d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d": goal(8)/"geometry/samples/inputs.json",
        "941cc11874c03197e85b37b40306969418147ce86ece4beeaa9c3fa7da28d0ab": L/"lock.json",
    })
    main()
