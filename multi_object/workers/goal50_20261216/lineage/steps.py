"""Balanced anchor solutions for G37; executed inside the fresh G36 stages folder."""
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
F = D.parent / "fit"
sys.path.insert(0, str(F))
from shared import read, sha, header, save, check

rows = []
for i, item in enumerate(read(F/"anchors.json")["rows"]):
    raw = read(F/f"fresh{i}.json")["row"]
    fitted = read(F/f"pred_fresh{i}.json")
    assert fitted["source"] == sha(F/f"fresh{i}.json")
    assert fitted["mesh"] == item["mesh"] == raw["mesh"]
    assert (item["s"],item["u"],i)==(raw["s"],raw["u"],raw["slot"])
    check(F/f"points_fresh{i}.npz",fitted["points"])
    poses = {arm:dict(depth=fitted["balanced_corrected"][arm], dense=fitted["poses"][arm])
             for arm in ("joint","framewise")}
    rows.append(dict(**item,cache=raw["cache"],factor=fitted["depth"],points=fitted["points"],poses=poses))
assert len(rows)==16
save(D/"steps.json",dict(**header(__file__),dense=sha(F/"dense.py"),wheel=fitted["wheel"],rows=rows))
