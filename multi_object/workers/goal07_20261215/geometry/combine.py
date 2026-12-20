"""Freeze silhouette-gated shape updates and recover supported poses only on missing frames."""
from source import *
import model, os
J=D.parent/'joint'
q=read(J/'locked.json')
a=read(D/'affine/lock.json')
assert sha(J/'locked.json')=='f25e9880b69ccc824d08020e75c852f76bfadb4864b94959c1e8cb41bc72f98a'
assert q['script']==sha(J/'freeze.py') and q['depth']==sha(G/'depth/frozen.json')
assert a['bundle']==sha(M/'bundle.json') and a['source']==sha(D/'source.py') and a['algo']==sha(D/'model.py')
assert a['script']==sha(D/'affine.py')
dest=D/'combined';dest.mkdir()
rows=[]
for b in a['rows']:
    s,u=b['s'],b['u'];t=scenes[s][u]; assert t['mesh_sha256']==b['mesh']
    r=dict(s=s,u=u,mesh=b['mesh'],label=b['label'],added=[])
    if b['accepted']:
        assert b['after']<.95*b['before'] and 3*b['wins']>=2*len(b['valid'])
        os.link(checked(D/'affine'/b['file'],b['sha256']),dest/b['file'])
        r.update(file=b['file'],sha256=b['sha256'])
    pair=q['scenes'][s][u]; poses=t['poses'].copy()
    if pair['sha']==t['mesh_sha256'] and pair['factor']==t['depth_ratio']:
        for f in pair['extra']:
            i=str(int(f))
            if i in poses: continue
            v=pair['poses']['joint'][f]
            assert v==pair['poses']['framewise'][f] and pair['maskhash']
            if not .9<=v['scale']/t['scale']<=1.1: continue
            # Clamp the fallback to the existing shared scale around the canonical centroid.
            x=cloud(s,u,t).mean(0)
            R=np.asarray(v['rotation']); assert np.linalg.det(R)>0 and np.allclose(R.T@R,np.eye(3),atol=1e-5)
            y=np.asarray(v['translation'])+R@x*(v['scale']/t['scale']-1)
            poses[i]=dict(rotation=v['rotation'],translation=y.tolist())
            r['added'].append(i)
        if r['added']:
            p=dest/(s+'_'+u+'.json')
            output(p,poses)
            r.update(posefile=p.name,posehash=sha(p),mask=pair['maskhash'])
    print(s,t['label'],b['accepted'],r['added'])
    rows.append(r)
assert set(keys)=={(r['s'],r['u'])for r in rows}
output(dest/'lock.json',dict(method='combined',bundle=sha(M/'bundle.json'),source=sha(D/'source.py'),script=sha(Path(__file__)),affine=sha(D/'affine/lock.json'),masklock=sha(J/'locked.json'),rows=rows))
