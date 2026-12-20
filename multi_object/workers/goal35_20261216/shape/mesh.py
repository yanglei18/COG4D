"""Apply corrections selected using masks and independent poses before any scoring."""
from capture import *
from inspect27 import write_mesh_ply,normal_check,read_ascii_mesh_ply
from perspective import estimate
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

control=B/'goal19_20261215/depth/independent.json'
ind=load(control,'d67d748f25b071d3733b3890f7406c434021d99070ec7b4ff31af41bf73cd55a')
indrows={(t['s'],t['u']):t for t in ind['rows']}
obs=load(D/'inputs/inputs.json','81d8666d425b1a086e5e9a2b2f457c20a9f04643cd49c4fd9eaa31c9be03b4d0')
assert obs['script']==sha(D/'capture.py')
db={(m,t['s'],t['u']):t for m,data in source.items() for t in data['rows']}

def refine(t):
    m,s,u=t['model'],t['s'],t['u']
    r=db[m,s,u]
    assert r['hash']==t['mesh']
    row={'model':m,'s':s,'u':u,'mesh':t['mesh'],'changed':False,'reason':'outside domain'}
    if 'file' not in t:return row
    with np.load(checked(D/t['file'],t['sha'])) as data:
        fields=dict(data)
    assert not set(t['exclude']).intersection(map(int,fields['i']))
    d=fields['d'];U=np.array(t['U']);c=np.array(t['c'])
    if m=='bridge':
        rec=indrows[s,u]
        assert rec['mesh']==r['hash']
        poses=rec['poses']['framewise_independent']
        assert poses.keys()==r['poses'].keys()
        with np.load(checked(B/r['visible'],r['cache'])) as cam:
            for k,i in enumerate(fields['i']):
                T=cam['T'+str(i)].astype(float)
                q=poses[f'{i:05d}']
                M=np.array(q['rotation'])
                factor=q['scale']/r['scale']
                fields['W'][k]=T[:3,:3].T@M@U
                fields['C'][k]=(T[:3,:3].T@(M@(c*factor)+q['translation']-T[:3,3]))/factor
    fit=estimate(**fields)
    row.update(fit)
    print(m,s,fit['reason'],*[np.round(fit[k],4) for k in ('factors','relative','win','mad') if k in fit],flush=True)
    if fit['reason']!='accepted':return row
    factors=np.array(fit['factors'])
    v,f,col,X=points(r)
    A=(U*factors)@U.T
    assert np.linalg.det(A)>0 and np.linalg.norm(U.T@U-np.eye(3))<1e-5
    center=c/r['scale']
    changed=(v-center)@A+center
    path=D/(m+'_'+s+'_'+u+'.ply')
    if not path.exists():
        write_mesh_ply(path,changed,f,col)
    v2,f2,col2=read_ascii_mesh_ply(path)
    assert np.allclose(v2,changed,atol=2e-6) and np.array_equal(f2,f) and np.array_equal(col2,col)
    row.update(changed=True,file=path.name,hash=sha(path),normals=normal_check(v,f,v2),vertices=len(v),faces=len(f))
    return row

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool: rows=list(pool.map(refine,obs['rows']))
    write(D/'mesh.json',dict(seed=0,formal=False,inputs=sha(D/'inputs/inputs.json'),script=sha(Path(__file__)),solver=sha(D/'perspective.py'),control=sha(control),wheel=sha(wheel),sources=dict(history=obs['src'],bridge=obs['raw']),rows=rows))
