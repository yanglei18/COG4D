"""Isolate the final acceleration regularizer under equal geometry, poses, inputs and weights."""
import sys,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
S=here.parent/'solve'
assert hashlib.sha256((S/'run.py').read_bytes()).hexdigest()=='baf4a6adae6ef1ca6708f111aa7067d7a9a0d73be71545010877861de95a4b15'
sys.path.insert(0,str(S))
import run as compare
from run import check,read,sha,save,header,load,stable_seed,sample_mesh_surface,read_ascii_mesh_ply,np,B,G,lock,prior
record=read(S/'pred.json','54035f690986dfe7749d50a4cfdb9e9bfaf729dcc05ef405a758e14a48d2f836')
post=B/'goal43_20261216/path'
dense=read(post/'post.json','0b357209253830ce43355ab2b50ac9635a3f332f7b682172dba2691417bcd144')
def fit(i):
    r,d,_,_=load(i)
    ref=read(S/f'fit{i}.json',record['files'][i])
    old=read(compare.S/f'fit{i}.json',prior['files'][i])
    s,u=d['s'],d['u']
    x,f,_=read_ascii_mesh_ply(check(B/d['path'],d['mesh']))
    model=sample_mesh_surface(x,f,4096,stable_seed(0,u))
    with np.load(check(G/(s+'.npz'),lock['scenes'][s]['hash']))as z:X=z['X']
    main=next(q for q in read(post/f'post_{s}.json',dense['files'][s])['rows']if q['u']==u)
    assert main['mesh']==d['mesh']==ref['mesh'] and old['points']==d['points']==ref['points']
    keys=sorted(ref['poses']['visible'])
    assert sorted(old['poses']['silhouette'])==keys==sorted(main['poses'])
    m=read((compare.new if i==10 else compare.last)/'direct'/f'pred_fresh{i}.json',dhash(i))
    assert m==d
    center=[];shift=[];weights=[];maincenters=[];mainoffsets=[]
    fp=(compare.new if i==10 else compare.last)/'fit'/f'points_fresh{i}.npz'
    with np.load(check(fp,d['points']))as points:
        for k in keys:
            a=old['poses']['silhouette'][k];j=int(k)
            R=X[j,:3,:3];T=X[j,:3,3]
            shape=a['scale']*model@np.array(a['rotation']).T
            mid=shape.mean(0)
            cen,w=compare.location(points[str(j)][:,3:].astype(float)*d['depth'],(shape-mid)@R,(a['translation']+mid-T)@R)
            center.append(cen@R.T+T);shift.append(mid);weights.append(w)
            g=main['poses'][k]
            off=(g['scale']*model@np.array(g['rotation']).T).mean(0)
            maincenters.append(g['translation']+off);mainoffsets.append(off)
    weights=np.array(weights)
    assert np.array_equal(weights,ref['weights']['visible'])
    center=np.asarray(center)
    def smooth(v):return compare.smooth(np.asarray(v),list(map(int,keys)),weights)
    y=smooth(center)
    exact=[ref['poses']['visible'][k]['translation']for k in keys]
    assert np.array_equal(y-shift,exact)
    def encode(v):return {k:c.tolist()for k,c in zip(keys,v,strict=True)}
    return dict(i=i,s=s,u=u,n=len(keys),t0=encode(center-shift),t43=encode(smooth(maincenters)-mainoffsets),
        mean=float(np.linalg.norm(y-center,axis=1).mean()),main=sha(post/f'post_{s}.json'))
def dhash(i):return read(B/'goal43_20261216/lift/inputs.json',record['inputs'])[i]['pred']
if __name__=='__main__':
    with ProcessPoolExecutor(8)as pool:rows=list(pool.map(fit,range(16)))
    assert sum(r['n']for r in rows)==1944
    save(here/'pred.json',dict(**header(__file__),operator=sha(S/'run.py'),upstream=sha(S/'pred.json'),dense=sha(post/'post.json'),rows=rows))
    print('done',time.ctime(),sha(here/'pred.json'))
