"""CPU preparation of exact Pi3 confidence and closest pointmap index for native matching."""
import torch, json, hashlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
D=Path(__file__).resolve().parent
N=D.parents[1]/'goal10_20261215/match/native'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(N/'lock.json')=='65f19aab10d2db712844c5b2251a34954e20ec986abde729f376235daca9958f'
source=json.loads((N/'lock.json').read_bytes())['scenes']
torch.set_num_threads(1)
def one(s):
    src=N/(s+'.npz')
    assert sha(src)==source[s]['hash']
    with np.load(src)as z:conf=z['conf']
    tmp=D/(s+'.part.npy')
    dest=D/(s+'.npy')
    assert not dest.exists()
    out=np.lib.format.open_memmap(tmp,mode='w+',dtype=conf.dtype,shape=(len(conf),1080,1920))
    for i in range(len(conf)):
        out[i]=torch.nn.functional.interpolate(torch.as_tensor(conf[i])[None,None],size=(1080,1920),mode='bilinear',align_corners=False)[0,0].numpy().clip(0,1)
    out.flush()
    tmp.rename(dest)
    print(s,len(conf),flush=True)
    return s,sha(dest)
if __name__=='__main__':
    assert not (D/'preparation.json').exists()
    idx=torch.nn.functional.interpolate(torch.arange(378*672,dtype=torch.float32).view(1,1,378,672),size=(1080,1920),mode='nearest')[0,0].numpy().astype(int)
    np.save(D/'idx.npy',idx)
    with ProcessPoolExecutor(7)as pool:
        h=dict(pool.map(one,sorted(source)))
    with (D/'preparation.json').open('x')as f:
        json.dump(dict(idx=sha(D/'idx.npy'),conf=h,script=sha(Path(__file__)),src=sha(N/'lock.json')),f)
