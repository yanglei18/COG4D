from pathlib import Path
import hashlib,sys,time
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
L=D.parents[1]/'goal46_20261216/shape'
assert __debug__ and hashlib.sha256((L/'feed.py').read_bytes()).hexdigest()=='21b14380b25ca4b0bbfc5c65d5511e58f03d2834d9cfff28446093e3178d424a'
sys.path.insert(0,str(L))
from feed import np,read,check,sha,save,header,read_ascii_mesh_ply,write_mesh_ply,B
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
from cog4d.grounding.footprint import _orient
M=B/'goal47_20261216/mesh'
lock=read(M/'lock.json','db7569d0d3ce66e0d4624436699b4ccba452138e317fe7c4297492ce288e3e09')
anchor=read(L/'lock.json',lock['anchor'])
def meshes(i):
    a=anchor['rows'][i]
    assert i==a['i']
    seed=stable_seed(0,a['u']+':geometry')
    for m in [a]+[x for x in lock['rows'] if x['i']==i]:
        assert (m['s'],m['u'])==(a['s'],a['u'])
        if m is a:path=check(B/a['path'],a['src'])
        else:
            assert m['anchor']==a['src']
            path=check(M/m['file'],m['mesh'])
        v,f,c=read_ascii_mesh_ply(path)
        yield m.get('name','anchor'),v.astype(float),f,c,sample_mesh_surface(v,f,32768,seed)

def work(i):
    a=anchor['rows'][i]
    out=[]
    for name,v,f,c,P in meshes(i):
        A,o,d=_orient(P)
        if name=='anchor': U=A
        r=P@U
        lo,hi=np.quantile(r,[.005,.995],axis=0)
        dims=hi-lo
        depth=np.min(np.abs(np.abs((r-(lo+hi)/2)*2/dims)-1),axis=1)
        out.append(dict(name=name,dim=dims.tolist(),obb=d.tolist(),comp=np.quantile(depth,[.5,.8,.95]).tolist(),axes=A.tolist(),origin=o.tolist()))
    return dict(i=i,s=a['s'],u=a['u'],out=out)
if __name__=='__main__':
    with ProcessPoolExecutor(12) as pool:rows=list(pool.map(work,range(16)))
    save(D/'extent.json',dict(**header(__file__),lock=sha(M/'lock.json'),rows=rows))
    for r in rows:
        print(r['i'],r['s'], r['u'][-13:], 'flat', np.round(r['out'][0]['comp'][1],3),' '.join(','.join('%d'%t for t in np.round(np.array(z['dim'])/r['out'][0]['dim'][0]*1000)) for z in r['out']))
