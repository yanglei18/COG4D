"""Prepare per-trial code from pinned operators, changing file bindings only."""
from pathlib import Path
import hashlib,sys
A=Path("/opt/cog4d")
D=Path(__file__).resolve().parent
B=Path(sys.argv[1]).resolve()
pins={n:h for h,n in (line.split() for line in (D/"pins.sha256").read_text().splitlines())}
def change(x,a,b):
    if a not in x:raise ValueError(a)
    return x.replace(a,b)
def bind(name,x):
    path=B/name
    path.parent.mkdir(parents=True,exist_ok=True)
    compile(x,str(path),"exec")
    if path.exists():assert x==path.read_text(),path
    else:
        with path.open('x')as f:f.write(x)

for n,h in pins.items():
    p=A/n
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    x=p.read_text()
    if n.startswith(("round6/","round7/","round8/")) and not n.endswith("complete.py"):
        x=x.replace("multi_obj_ball_v1/run'","multi_obj_ball_v1/full/run'").replace("bottle/run'","bottle/full/run'")
    if n.endswith("/complete.py"):
        x=change(x,"../../round3/configs",str(A/"round3/configs"))
    if n=="round7/shape/fit.py":
        x=change(x,"assert sha(old/'decision.json')=='bb4e0b3c6724e1024e6b77e3d1b4d3be458b539929eaaad23dc29c16f5308023'","assert sha(old/'decision.json')==Path('../r6.sha').read_text().strip()")
    if n.endswith("/retry/retry.py"):
        x=change(x,"base/'round3/","Path('"+str(A)+"/round3/')/'")
        x=change(x,"Path('launch.sh')","Path("+repr(str(D/"run.sh"))+")")
    if n.endswith("/shape/choose.py"):
        x=change(x,"from refit import getmesh","def getmesh(s,t):return checked(B/t['asset'],t['mesh_sha256'])")
        x=change(x,"    g=next(","    r=r.parent/'full/run'\n    g=next(")
    if n.endswith("/geometry/source.py"):
        x=change(x,"G/'depth'","Path("+repr(str(A/"goal06_20261215/depth"))+")")
        x=x[:x.index("    candidates=")]+"    return checked(B/t['asset'],t['mesh_sha256'])\n"+x[x.index("scenes={"):]
    if n.endswith("/geometry/combine.py"):
        x=change(x,"assert sha(J/'locked.json')=='f25e9880b69ccc824d08020e75c852f76bfadb4864b94959c1e8cb41bc72f98a'","assert sha(J/'locked.json')==bundle['joint']")
    if n.split("/")[-1] in {"planefit.py","footprint.py","adaptive.py"}:
        start=x.index("for key, name in") if n.endswith("adaptive.py") else x.index("assert info['src']")
        end=x.index("meta",start) if n.endswith("adaptive.py") else x.index("\n",start)
        x=x[:start]+"assert sha(Q/'inputs.json')==read(C/'lock.json')['samples']\n"+x[end:]
    if n.endswith("camera/anchor.py"):
        x=change(x,"methods=('anchor','direct')","methods=('anchor',)")
        x=change(x,"        rr=next(row for row in read(rigid/'lock.json')['rows']if (row['s'],row['u'])==(s,u))","        rr=None  # only the unused direct arm reads rigid poses")
    if n.endswith("fusion/field.py"):
        x=change(x,"assert bundle['archive']=='fbb81762763de6f90dfd7a7a430a69cdcb7f5c0c2e9fb1dc3a56cc596f9c2499'","assert bundle['lock']==sha(G9/'shape/anchor/lock.json')")
    if n.startswith("goal06_20261215/shape/"):
        n="base/"+n.split("/")[-1]
    bind(n,x)
bind("goal02_20261215/visible/extract.py",(D/"poses.py").read_text())
bind("goal07_20261215/joint/freeze.py",(D/"assemble.py").read_text())
print("pinned operators",len(pins))
