"""Combine complete disjoint families of geometric updates by prediction-only eligibility."""
from source8 import *
import shutil
name=sys.argv[1]
parts=sys.argv[2:]
assert len(set(parts))==len(parts) and len(parts)>1 and name not in parts and all(x.isidentifier() for x in [name]+parts)
def main():
    out=D/name;out.mkdir()
    rows={key:record(*key)for key in keys}
    origin={}
    locks={}
    for part in parts:
        p=D/part
        locks[part]=sha(p/'lock.json');m=read(p/'lock.json')
        assert m['method']==part and m['parent']==sha(C/'lock.json') and m['source']==sha(D/'source8.py')
        assert len(m['rows'])==len(keys) and m['script'] in [sha(q) for q in D.glob('*.py')]
        for r in m['rows']:
            k=r['s'],r['u']
            assert r['mesh']==rows[k]['mesh']
            if 'file'not in r and 'posefile'not in r and r['scale']==record(*k)['scale']:continue
            assert k not in origin,k
            origin[k]=part
            for tag,h in [('file','sha256'),('posefile','posehash')]:
                if tag in r:
                    f=checked(p/r[tag],r[h])
                    assert f.name==r[tag] and not (out/f.name).exists()
                    if tag=='posefile':assert read(f).keys()==scenes[k[0]][k[1]]['poses'].keys()
                    shutil.copyfile(f,out/f.name)
            print(k[0],r['label'],part,flush=True)
            rows[k]=dict(r,origin=part)
    lock(name,list(rows.values()),__file__,components=locks)
if __name__=='__main__':main()
