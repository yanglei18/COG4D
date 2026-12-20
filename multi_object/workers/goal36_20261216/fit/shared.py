"""Immutable prediction inputs. No evaluation files are opened here."""
from pathlib import Path
from zipfile import ZipFile
import sys,json,hashlib,platform
import numpy as np
D=Path(__file__).resolve().parent
B=D.parents[1];J=D.parent/'rebuild'
H=B/'goal19_20261215/rebuild';P=H.parent/'depth'
G=B/'goal18_20261215/depth';N=B/'goal10_20261215/match/native'
U=B/'goal34_20261216/fit';Z=B/'goal35_20261216/shape'
SLOTS=(1,2,9,13,15)
def sha(f):
    with f.open('rb')as file:return hashlib.file_digest(file,'sha256').hexdigest()
def check(f,h):
    assert sha(f)==h,f
    return f
def read(f,h=None):
    return json.loads((check(f,h)if h else f).read_bytes())
def save(f,z):
    with f.open('x')as file:json.dump(z,file,allow_nan=False)
def install(folder,h):
    wheel=check(next(folder.glob('*.whl')),h)
    base=folder/'installed'
    with ZipFile(wheel)as z:
        for n in z.namelist():
            if n.startswith('cog4d/') and n.endswith('.py'):assert z.read(n)==(base/n).read_bytes(),n
            if '/share/cog4d/configs/'in n and n.endswith('.yaml'):assert z.read(n)==(base/'share'/n.split('/share/',1)[1]).read_bytes(),n
    sys.path.insert(0,str(base))
    return h
def row(z,s,u):
    return next(t for t in z['rows'] if (t['s'],t['u'])==(s,u)and t.get('model','bridge')=='bridge')
solved=read(H/'solved.json','e216e9d3d471eab7acec8cac76005150d2628891ec5a8fa03102f44215ae1b30')
plans=read(H/'verified.json',solved['proof'])['rows']
selected=read(Z/'refit.json','c6f2b4bca0d35c14ba144de69274cda0247a3ed913e3c6e9c7d5e05e7d7d2a98')
assert solved['seed']==selected['seed']==0
for i,(r,t) in enumerate(zip(solved['rows'],plans,strict=True)):
    assert (i,r['s'],r['u'],r['mesh'])==(t['index'],t['scene'],t['uid'],t['mesh'])
    assert (row(selected,r['s'],r['u'])['mesh']!=r['mesh'])==(i in SLOTS)
def header(path):
    return dict(formal=False,seed=0,script=sha(Path(path)),environment=[platform.python_version(),np.__version__],
                common=sha(Path(__file__)),baseline=sha(H/'solved.json'),selected=sha(Z/'refit.json'))
