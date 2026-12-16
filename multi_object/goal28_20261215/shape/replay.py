"""Use adjacent parallel intensity edges on the projected end face. Shared thickness, unchanged poses."""
from inputs import *
from inputs import _orient
sig='28af82343ec125e6d37b85bbceee5b3366871a04622d7bcfe5e762ec356c442f'
input=load(D/'independent.json',sig)
assert input['source']==sha(src)and input['kernel']==sha(D/'inputs.py')and input['code']==sha(D/'independent.py') and input['estimator']==sha(D/'edge.py')
def normal_check(v,f,a):
    def normals(v):
        p,q,r=v[f].astype(float).transpose(1,0,2)
        return np.cross(q-p,r-p)
    n,m=normals(v),normals(a)
    ok=np.linalg.norm(n,axis=1)>1e-13
    ratios=np.sum(m[ok]*n[ok],axis=1)/np.sum(n[ok]**2,axis=1)
    assert np.min(ratios)>0
    return float(np.min(ratios))


def work(t,r):
    valid=[q for q in t['frames']if q.get('valid')]
    train=[q for q in valid if (q['i']//10)%3!=1]
    held=[q for q in valid if (q['i']//10)%3==1]
    out=dict(train=len(train),held=len(held))
    if len(train)<12 or len(held)<8:return out
    ratio=np.median([q['ratio']for q in train])
    sign=np.sign(np.median([q['front']for q in train]))
    assert sign!=0
    val=np.array([q['ratio'] for q in held])
    v,f,col,X=points(r)
    U,c,d=_orient(X)
    z=(v.astype(float)*r['scale']-c)@U[:,2]
    top=sign*np.quantile((X-c)@U[:,2]*sign,.975)
    out.update(estimate=ratio*d[2],prior=d[2],top=top,sign=sign,arms={})
    for name,factor,base in [('independent_front',ratio,top),('independent_center',ratio,0.)]:
        # Same boundary and triangulation. Positive scaling leaves all signed normals consistent.
        new=v.astype(float)+((z-base)*(factor-1)/r['scale'])[:,None]*U[:,2]
        dst=D/(r['s']+'_'+r['u']+'_'+name+'.ply')
        assert not dst.exists()
        write_mesh_ply(dst,new,f,col)
        vv,ff,cc=read_ascii_mesh_ply(dst)
        assert np.array_equal(ff,f)and np.array_equal(cc,col)
        loss=np.abs(val-factor);old=np.abs(val-1)
        wins=int(np.sum(loss<old))
        out['arms'][name]=dict(file=dst.name,hash=sha(dst),ratio=float(factor),wins=wins,median_before=float(np.median(old)),median_after=float(np.median(loss)),eligible=bool(wins>=.65*len(val)and np.median(loss)<.9*np.median(old)),mindot=normal_check(v,f,vv))
        print(r['s'],name,out['arms'][name],flush=True)
    return out
if __name__=='__main__':
    rows=[]
    for r in frozen['rows']:
        item=dict(s=r['s'],u=r['u'],mesh=r['hash'])
        matches=[x for x in input['rows']if (x['s'],x['u'])==(r['s'],r['u'])]
        if matches:item.update(work(matches[0],r))
        rows.append(item)
    write(D/'replay.json',dict(formal=False,source=sha(src),script=sha(Path(__file__)),edge=sig,geometry=sha(D/'geometry.json'),kernel=sha(D/'inputs.py'),wheel=sha(wheel),seed=0,rows=rows))
