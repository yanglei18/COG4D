"""Counterfactual with per-frame pose estimates only. No joint pose, GT or sensor input."""
from edge import *
from inputs import _orient
def independent(r,U,c,d,cam,imgs,t):
    # Express the surface in the dimensions of the original completion, then apply each frame's scale.
    poses=r['poses']['framewise_independent']
    with np.load(checked(B/t['visible'],t['cache']))as a:
        for fid,q in sorted(poses.items()):
            i=int(fid)
            if 'u'+str(i)not in cam or 'T'+str(i) not in a:continue
            if 'x'+str(i) not in a or len(a['x'+str(i)])<512:continue
            T=a['T'+str(i)].astype(float)
            M=np.array(q['rotation'])
            W=T[:3,:3].T@M@U
            factor=q['scale']/t['scale']
            C=T[:3,:3].T@(M@(c*factor)+np.array(q['translation'])-T[:3,3])
            yield (None,dict(d=d*factor),i,W,C,cam['K'],cam['u'+str(i)],imgs[i])
if __name__=='__main__':
    plan=load(D/'geometry.json','47ab0b1ee5967a8ba0ec5e6eec61c72484330b6d024f8ea646918bc00c105e36')
    assert plan['source']==sha(src)and plan['script']==sha(D/'inputs.py')
    ctrl=B/'goal19_20261215/depth/independent.json'
    fw=load(ctrl,'d67d748f25b071d3733b3890f7406c434021d99070ec7b4ff31af41bf73cd55a')
    rows=[]
    for r,t in zip(frozen['rows'],plan['rows'],strict=True):
        t['d']=t['size'];d=t['d']
        if t['n']<24 or not (d[2]<.30*d[1]and d[1]>.55*d[0]and t['median']<.14):continue
        s,u=r['s'],r['u']
        v,f,col,X=points(r)
        U,c,d=_orient(X)
        assert np.allclose(d,t['d'])
        scene=series[s]
        root=B/'round3/runs'/scene['run']/'run'
        imgs=load(root/'inputs/sequence_manifest.json',scene['sequence_sha'])['frames']
        record=next(q for q in contours['rows']if(q['s'],q['u'])==(s,u))
        jobs=[]
        with np.load(checked(Q/record['file'],record['sha256']))as cam:
            other=next(q for q in fw['rows']if (q['s'],q['u'])==(s,u))
            assert other['mesh']==r['hash']
            jobs=list(independent(other,U,c,d,cam,imgs,r))
        with ProcessPoolExecutor(8)as pool:res=list(pool.map(edge_profile,jobs,chunksize=2))
        print(s,len(res),sum('ratio'in a for a in res),flush=True)
        for label in ['train','held']:
            part=[a for a in res if a.get('valid')and ((a['i']//10)%3==1)==(label=='held')]
            print(s,label,len(part),np.round(np.quantile([a['ratio']for a in part],[.1,.5,.9]),4) if part else None,flush=True)
        rows.append(dict(s=s,u=u,mesh=r['hash'],contours=record['sha256'],sequence=scene['sequence_sha'],frames=res))
    write(D/'independent.json',dict(independent=sha(ctrl),estimator=sha(D/'edge.py'),formal=False,source=sha(src),code=sha(Path(__file__)),geometry=sha(D/'geometry.json'),kernel=sha(D/'inputs.py'),wheel=sha(wheel),seed=0,version=[platform.python_version(),np.__version__,cv2.__version__],rows=rows))
