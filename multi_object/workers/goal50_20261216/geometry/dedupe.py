"""Storage optimization applied only after each stage has finished and written hashes."""
from setup import D,sha
from pathlib import Path
import os,sys
pool=D/'.g50-large'
pool.mkdir(exist_ok=True)
saved=0
for name in sys.argv[1:]:
    target=Path(name).resolve()
    assert target.is_relative_to(D) and target.relative_to(D).parts[0] in ('r1','r2','r3')
    for f in target.rglob('*'):
        if f.suffix not in ('.npy','.npz','.ply') or f.is_symlink() or f.stat().st_size<1024**2:continue
        if f.stat().st_nlink>1:continue
        h=sha(f);dest=pool/h
        try:os.link(f,dest)
        except FileExistsError:
            assert sha(dest)==h
            tmp=f.with_name(f.name+'.g50-dedup')
            os.link(dest,tmp);os.replace(tmp,f)
            saved+=dest.stat().st_size
print('saved_bytes',saved,flush=True)
