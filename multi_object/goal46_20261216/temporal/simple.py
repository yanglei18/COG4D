"""Same center-only refinement with fixed uniform confidence. No evaluation inputs."""
from predict import *
def calc(i):
    _,d,_,_=load(i)
    s,u=d['s'],d['u']
    v,f,_=read_ascii_mesh_ply(check(B/d['path'],d['mesh']))
    mesh=sample_mesh_surface(v,f,4096,stable_seed(0,u))
    q=next(q for q in read(post/f'post_{s}.json',dense['files'][s])['rows']if q['u']==u)
    assert q['mesh']==d['mesh']
    keys=sorted(q['poses']);poses=[q['poses'][k]for k in keys]
    assert len({p['scale']for p in poses})==1
    offset=np.array([(p['scale']*mesh@np.array(p['rotation']).T).mean(0)for p in poses])
    centers=offset+np.asarray([p['translation']for p in poses])
    fitted=compare.smooth(centers,list(map(int,keys)),np.ones(len(keys)))
    return dict(s=s,u=u,i=i,n=len(keys),translations=dict(zip(keys,(fitted-offset).tolist(),strict=True)))
if __name__=='__main__':
    with ProcessPoolExecutor(8)as pool:rows=list(pool.map(calc,range(16)))
    path=here/'simple.json'
    save(path,dict(**header(__file__),source=sha(here/'pred.json'),operator=sha(S/'run.py'),rows=rows))
    print(time.ctime(),sha(path))
