"""Uniform shape-only proposals. Never read any evaluation targets."""
from measure import *
from feed import Source,render
check(L/'field.py','ad550998a90d59427c53d37c865913460925f4a60a33a110a08b1421a05c2bef')
from field import stats
C=B/'goal38_20261216/shape'
check(C/'outline.py','33bfdd5c3141dd01df18892adfdb5e11cbac9ad2a4bb0f14c83ebbf58e6ddf1f')
sys.path.append(str(C))
from outline import polar
uniform=read(L.parent/'temporal/simple.json',lock['simple'])
ext=read(D/'extent.json')
check(D/'measure.py',ext['script'])
assert ext['lock']==sha(M/'lock.json')
def propose(i,v,x):
    record=ext['rows'][i]
    assert record['i']==i
    info=record['out']
    q=info[0]
    d=np.array(q['dim'])
    U,c=np.array(q['axes']),np.array(q['origin'])
    tied={}
    # Planar package: regularize thickness, retain fitted dimensions of both long axes.
    if q['comp'][1]<.15 and .6<d[1]/d[0]<1. and .2<d[2]/d[1]<.6:
        other=[np.asarray(k['dim']) for k in info[1:]]
        # thickness-to-geometric-mean ratio in the fixed frame, robust over renders and seeds
        ratios=[np.log((a[2]/d[2])/np.sqrt(np.prod(a[:2]/d[:2]))) for a in other]
        ratio=np.exp(.5*np.clip(np.median(ratios),-.2,.2))
        tied['flat']=((v-c)@U*[1,1,ratio])@U.T+c
    # Elongated body of revolution. First improve cylindrical sections, independently test aspect.
    if d[1]/d[0]<.5 and .85<d[2]/d[1]<1.18:
        model=polar(x,U[:,0])
        if model is not None:
            Y,o,h,r,e=model
            pc=(x-o)@Y
            z=(v-o)@Y
            centers=np.linspace(-.48,.48,65)
            rr=np.linalg.norm(pc[:,:2],axis=1)
            profile=np.array([np.median(rr[abs(pc[:,2]/h-t)<.012]) for t in centers])
            R=np.interp(z[:,2]/h,centers,profile)
            rad=np.linalg.norm(z[:,:2],axis=1)
            gate=np.clip((.48-abs(z[:,2])/h)/.05,0,1)*np.clip((rad/R-.60)/.25,0,1)
            fac=1+gate*.7*np.clip(R/np.maximum(rad,r*.1)-1,-.08,.08)
            tied['axial']=o+np.column_stack([z[:,:2]*fac[:,None],z[:,2]])@Y.T
            rat=np.array([np.sqrt(np.prod(b['dim'][1:]))/b['dim'][0] for b in info])
            factor=np.exp(.5*np.clip(np.log(np.median(rat)/rat[0]),-.2,.2))
            tied['aspect']=o+(z*[factor**(1/3),factor**(1/3),factor**(-2/3)])@Y.T
    # Isotropic prior only for approximately spherical bodies with appreciable distortion.
    if min(d)/max(d)>.8:
        cen=x.mean(0)
        for _ in range(6):
            y=x-cen
            radii=np.linalg.norm(y,axis=1)
            r=np.median(radii)
            cen+=np.linalg.lstsq(y/radii[:,None],radii-r,rcond=None)[0]
        if .015<np.std(radii)/r<.06 and np.quantile(abs(radii/r-1),.99)<.15:
            q=v-cen
            tied['round']=v+.7*q*np.clip(r/np.linalg.norm(q,axis=1)[:,None]-1,-.12,.12)
    return tied
def work(i):
    a=anchor['rows'][i]
    _,v,f,c,x=next(meshes(i))
    prop=propose(i,v,x)
    r=dict(i=i,s=a['s'],u=a['u'],src=a['src'],path=a['path'],variants={},choice='uniform')
    if not prop:return r
    src=Source(i)
    assert np.array_equal(v,src.v) and src.details['src']==a['src']
    trans=uniform['rows'][i]
    assert (trans['s'],trans['u'])==(src.s,src.u)
    for k,t in trans['translations'].items():src.poses[int(k)]['translation']=t
    ids=[j for j in src.ids if j//10%3==1 and j not in {p['idx']for p in lock['rows'] if p['i']==i}]
    if len(ids)>20:ids=[ids[j]for j in np.linspace(0,len(ids)-1,20).round().astype(int)]
    arms={'uniform':v}
    for key,n in prop.items():
        path=D/f'{key}_{i}.ply'
        assert not path.exists() and np.isfinite(n).all()
        write_mesh_ply(path,n,f,c)
        y,h,b=read_ascii_mesh_ply(path)
        assert np.allclose(y,n,atol=2.e-6) and np.array_equal(h,f) and np.array_equal(b,c)
        arms[key]=y.astype(float)
        r['variants'][key]=dict(file=path.name,mesh=sha(path),dims=(np.ptp((y-v)@np.array(ext['rows'][i]['out'][0]['axes']),axis=0)/np.ptp(v,axis=0).max()).tolist())
    r['input']=src.details
    extent=float(np.ptp(v,axis=0).max())
    held=[]
    for j,m,o,R,t in src.frames(ids):
        values={}
        for key,w in arms.items():
            u=render(w,src.f,R,t,src.J)
            a0=stats(u,m,o,src.J,extent) if u is not None else None
            if a0 is not None:values[key]=a0[:3]
        if len(values)==len(arms):held.append([j,values])
    r['held']=held
    best=.0
    for key,w in r['variants'].items():
        if len(held)<6:continue
        delta=np.array([[vals[key][k]-vals['uniform'][k] for k in (0,1)] for j,vals in held])
        gain,err=delta.mean(0)
        w.update(iou=float(gain),depth=float(err),win=float(np.mean(delta[:,0]>0)))
        if gain>best and w['win']>.5 and err<=.0001:
            best=gain
            r['choice']=key
        print(i,key,round(gain,6),round(err,6),w['win'],r['choice'],flush=True)
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(10) as pool:rows=list(pool.map(work,range(16)))
    path=D/'lock.json'
    save(path,dict(**header(__file__),measure=sha(D/'extent.json'),anchor=lock['anchor'],simple=lock['simple'],rows=rows))
    print(sha(path))
