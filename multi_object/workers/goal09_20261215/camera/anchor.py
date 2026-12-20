"""Test spherical object support by a shallow circular vessel. No labels or evaluator access."""
from relation import *
from scipy.optimize import least_squares
from scipy.sparse import diags,vstack
import scipy
def optimize(A,B,W,R,H,r,i):
    n=len(A)
    ray=A/np.linalg.norm(A,axis=1,keepdims=True)
    def geom(x):
        c=A+ray*(x*r)[:,None]
        gap=np.einsum('ni,nij->nj',B-c,W)
        z=gap[:,2]+.45*H-r
        edge=np.linalg.norm(gap[:,:2],axis=1)+r-.97*R
        return c,z/r,edge/r
    x=np.zeros(n)
    _,z,edge=geom(x)
    plausible=(abs(z)<.55)&(abs(edge)<.65)
    if n<20 or np.mean(plausible)<.72 or not .2<r/R<.85 or not .55<H/r<1.9:return
    def residual(x):
        c,z,e=geom(x)
        return np.r_[x/.45,z/.11,np.maximum(e,0)/.085,np.diff(x)/np.maximum(1,np.diff(i))/.15]
    ident=diags(np.ones(n))
    chain=diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n))
    jac=vstack([ident,ident,ident,chain]).tocsr()
    res=least_squares(residual,x,jac_sparsity=jac,loss='soft_l1',max_nfev=45,ftol=1.e-6)
    c,final,tail=geom(res.x)
    stats=[np.median(abs(z)),np.median(abs(final)),np.mean(np.maximum(edge,0)),np.mean(np.maximum(tail,0))]
    if not res.success or np.max(abs(res.x))>1.5:return
    return c,stats
def run():
    methods=('anchor','direct')
    for m in methods:(ROOT/m).mkdir()
    base={(s,u):dict(s=s,u=u,mesh=t['mesh_sha256'],label=t['label'],scale=t['scale']) for s,T in scenes.items()for u,t in T.items()}
    rows={m:{k:v.copy()for k,v in base.items()}for m in methods}
    for s,v,u,b,k in pairs():
        U,c,d=b;o,r=k
        cache=load((s,v))
        orig=scenes[s][u]
        rigid=GEO/'rigid'
        rr=next(row for row in read(rigid/'lock.json')['rows']if (row['s'],row['u'])==(s,u))
        for m in methods:
            if m=='direct' and rr['accepted']:
                scenes[s][u]=dict(orig,scale=rr['scale'],poses=read(checked(rigid/rr['posefile'],rr['posehash'])))
                k=classify(s,u)[1:]
            data=list(relative(s,v,u,b,k));scenes[s][u]=orig
            if not data:continue
            i,_,_,_,W,A,B,_=zip(*data)
            res=optimize(np.array(A),np.array(B),np.array(W),d[:2].mean()*.5,d[2],k[1],np.array(i))
            if res is None:continue
            C,stats=res
            print(s,m,k[1],stats,flush=True)
            row=rows[m][s,v]; assert 'posefile' not in row
            poses=scenes[s][v]['poses']
            delta={j:cache['T'+str(j)][:3,:3]@(q-p)for j,p,q in zip(i,A,C)}
            out={a:dict(z,translation=(np.array(z['translation'])+delta.get(int(a),0)).tolist()) for a,z in poses.items()}
            file=ROOT/m/(s+'_'+v+'.json')
            output(file,out)
            row.update(posefile=file.name,posehash=sha(file),observations=list(map(int,i)),stats=stats)
            if m=='direct' and rr['accepted']:
                import shutil
                shutil.copyfile(checked(rigid/rr['posefile'],rr['posehash']),ROOT/m/rr['posefile'])
                rows[m][s,u].update(scale=rr['scale'],posefile=rr['posefile'],posehash=rr['posehash'],rigid=sha(rigid/'lock.json'))
    for name in methods:
        output(ROOT/name/'lock.json',dict(method=name,parent=sha(LOCK),script=sha(Path(__file__)),source=sha(D/'relation.py'),geometry=sha(ROOT/'shape.py'),model=sha(GEO/'vessel.py'),samples=sha(GEO/'samples/inputs.json'),rows=list(rows[name].values()),seed=0,numpy=np.__version__,scipy=scipy.__version__))
if __name__=='__main__':run()
