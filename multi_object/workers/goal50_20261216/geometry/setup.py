"""Prepare pinned model scripts. All prediction paths are relative to the new trial."""
from pathlib import Path
import hashlib, json, shutil, sys
D=Path(__file__).resolve().parents[1]
H=D.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
spec={
'06/geometry/infer.py':'7d4a358dcc8cf38c4c4c263188428178c52a75041ce790dd55a104fd2e55eebc',
'06/geometry/mono.py':'3e511f726ea9da8322f3f6207bd3cf9b6c825081f47ff617074c354e7db83cde',
'06/depth/extract.py':'1bd5e911d2de38385e2542bbdf883395fc0f80de058f740c2ff93cd59522607c',
'10/match/infer10.py':'653cfac6ca44148f2218014a0391d654eaffadd81c5106971c3b3e64eac33eae',
'17/rebuild/prepare.py':'5b731435ad9470fbb9eb6a9dfe92111242c6dccb8fb62972de59816993771a98',
'18/depth/extract.py':'0758c535f38cd98ff53277203882cbe2a302024ae9b8ceb955c4566bd5aab28f'}
wheels={'06/depth':'5e998d2bbe21d6f1e99df491f0327aadba563faeb0ba0a051a4727d6db263c34','09/package/final':'48c5e337760cdf9b633d71dcb284da3c2306fbdd2da65167ab18cdc74d15a4fd','17/package':'8b5709797a461df43671ed88963ebee70e30f4c31a630f60eaaf88c670f860bf'}
old="split=read(checked(read(checked(read(root/'full_run_manifest.json')['foundation_run_manifest']))['decomposition_manifest']))"
new="""assert sha(root/'run_manifest.json')==read(root/'full_run_manifest.json')['foundation_sha']
    split=read(checked(read(root/'run_manifest.json')['decomposition_manifest']))"""
def rel(k):return Path('goal'+k[:2]+'_20261215')/k[3:]
def run(B,stage):
    assert B.parent==D and B.name in ('r1','r2','r3')
    data={}
    native=stage=='native'
    if native:
        f=B/'goal10_20261215/match/native/lock.json'
        meta=read(f)
        assert meta['seed']==0 and meta['archive']==sha(B/'round3/seven.json') and meta['script']==spec['10/match/infer10.py']
        assert sum(v['frames']for v in meta['scenes'].values())==991
        data['native']=sha(f)
    for k,h in wheels.items():
        wheel=next((H/rel(k)).glob('*.whl'))
        assert sha(wheel)==h
        target=B/rel(k)/wheel.name
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():shutil.copyfile(wheel,target)
        assert sha(target)==h
        data[k]=h
    for k,h in spec.items():
        if (int(k[:2])>=17)!=native:continue
        src=H/rel(k);dest=B/rel(k)
        assert sha(src)==h
        text=src.read_text()
        if 'extract.py' in k:
            assert text.count(old)==1
            text=text.replace(old,new)
        if native:
            ref='65f19aab10d2db712844c5b2251a34954e20ec986abde729f376235daca9958f'
            assert text.count(ref)==1
            text=text.replace(ref,data['native'])
        compile(text,str(dest),'exec')
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():assert dest.read_text()==text
        else:
            with dest.open('x')as out:out.write(text)
        data[k]=dict(original=h,current=sha(dest))
    print(json.dumps(data),flush=True)
    with (B/('geometry_'+stage+'.json')).open('x')as out:json.dump(data,out,indent=1)
if __name__=='__main__':run(Path(sys.argv[1]).resolve(),sys.argv[2])
