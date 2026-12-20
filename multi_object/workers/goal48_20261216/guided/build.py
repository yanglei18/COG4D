"""Uniform four-prediction agreement and depth-preserving pose refinement."""
from pathlib import Path
import sys,hashlib
D=Path(__file__).resolve().parent
G=D.parent/'shape'
sys.path.insert(0,str(G))
from measure import *
from feed import Source,render
from scipy.spatial.transform import Rotation
from box_consensus import consensus_thickness
D=Path(__file__).resolve().parent
H=D.parent/'handle'
frame=read(H/'frame.json','672565cc9a610879ade9bf7b0d67ddd2562a20b4db9ed4513bc54e3da85b8341')
measure=read(H/'lock.json','316ebbf7d4b92db1422942a9c1e8965739eaf65b6cfa4ab53578b469264898c1')
check(H/'build.py',measure['script'])
uniform=read(L.parent/'temporal/simple.json',lock['simple'])
control=read(G/'lock.json','a7e850850066aee89703c087905f6a4b8950f82b82ceb16c8c3c21a8613717e7')
def work(i):
    a=anchor['rows'][i]
    rec=dict(i=i,s=a['s'],u=a['u'],src=a['src'],path=a['path'],choice='uniform',variants={})
    old=control['rows'][i]
    iterator=meshes(i)
    _,v,f,c,x=next(iterator)
    cand=[z[-1]for z in iterator]
    result=consensus_thickness(x,cand)
    if result is not None:
        box,factor=result
        print(i,'agreement',factor)
        rec['factor']=factor
        out=box.deform(v,np.array([1.,1.,factor]))
        path=D/f'depth_{i}.ply'
        assert not path.exists()
        write_mesh_ply(path,out,f,c)
        new,h,k=read_ascii_mesh_ply(path)
        assert np.array_equal(h,f) and np.array_equal(c,k) and np.allclose(new,out,atol=2e-6)
        src=Source(i)
        prev={j:vals['uniform'][0]for j,vals in old.get('held',[])}
        for key,t in uniform['rows'][i]['translations'].items():src.poses[int(key)]['translation']=t
        values=[]
        for j,m,obs,R,t in src.frames(sorted(prev)):
            def iou(y):
                z=render(y,src.f,R,t,src.J)>0
                return float((z&m).sum()/(z|m).sum())
            assert iou(v)==prev[j]
            values.append(iou(new)-prev[j])
        rec['holdout']=values
        if len(values)>=6 and np.median(values)>.002 and np.mean(values)>.002:
            rec['variants']['agree']=dict(file=path.name,mesh=sha(path))
            rec['choice']='agree'
    if a['src']!=frame['mesh']:return rec
    src=Source(i)
    previous=measure['rows'][i]
    poses=previous['variants']['joint']['poses']
    tip=previous['variants']['tip']
    spec=dict(tip,file=str(H/tip['file']))
    moved,ff,_=read_ascii_mesh_ply(check(H/tip['file'],tip['mesh']))
    assert np.array_equal(ff,src.f)
    center=np.array(frame['center']);rad=frame['radius']
    for key,t in uniform['rows'][i]['translations'].items():src.poses[int(key)]['translation']=t
    modes=['pivot','ray','blend']
    proposals={k:{} for k in modes}
    rec['frames']=[]
    for j,m,obs,R,t in src.frames(sorted(map(int,poses))):
        f=f'{j:05d}'
        X=src.X[j]
        p=poses[f]
        A=Rotation.from_matrix(X[:3,:3]).as_matrix()
        z=src.poses[j]
        Q=A.T@np.array(z['rotation'])
        C=Q@center+A.T@(np.array(z['translation'])-X[:3,3])/src.scale
        R1=A.T@Rotation.from_matrix(p['rotation']).as_matrix()
        C1=R1@center+A.T@(np.array(p['translation'])-X[:3,3])/src.scale
        C1=C1*(C[2]/C1[2])
        def iou(V,P):
            d=render(moved,src.f,V,P-V@center,src.J)>0
            return float((d&m).sum()/(d|m).sum())
        base=iou(Q,C)
        scores={'base':base}
        for mode,w in zip(modes,[0.,1.,.5],strict=True):
            dest=C+w*(C1-C)
            assert abs(dest[2]-C[2])<1e-10
            now=iou(R1,dest)
            scores[mode]=now
            if now<=base+.002:continue
            r=A@R1
            trans=A@(dest-R1@center)*src.scale+X[:3,3]
            assert np.linalg.norm(r.T@r-np.eye(3))<1e-8 and abs(np.linalg.det(r)-1)<1e-8
            proposals[mode][f]=dict(rotation=r.tolist(),translation=trans.tolist())
        rec['frames'].append([j,scores])
    print(i,'accepted',[(k,len(ps))for k,ps in proposals.items()])
    rec['variants']={'tip':spec,**{k:dict(**spec,poses=ps)for k,ps in proposals.items()}}
    rec['choice']='pivot'
    return rec
if __name__=='__main__':
    with ProcessPoolExecutor(12)as pool:rows=list(pool.map(work,range(16)))
    path=D/'lock.json'
    save(path,dict(**header(__file__),anchor=lock['anchor'],simple=lock['simple'],consensus=sha(D/'box_consensus.py'),rows=rows))
    print(sha(path))
