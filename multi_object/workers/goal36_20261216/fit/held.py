"""Rebuild dense support after removing new MASt3R endpoints exactly as G19."""
from shared import *
from scipy.spatial import cKDTree
wheel=install(Z,'2c0584e99babb7e05cfe985b15c96359fe66b859d36734f9c2b1d60f7574e569')
from cog4d.evaluation.geometry import stable_seed
lock=read(G/'lock.json','7c37b9033c9081fbc83710bbf158b9b11750766ac02b3911c8d57e451c14ca32')
prior=read(P/'pairs.json','871d0f80c9e98c24bb8b4c82b42b3be5624c1b4cb16b5d5e8f061590a32e926d')
old=B/'goal17_20261215/rebuild'
pr=read(old/'preparation.json','02ef2a9a41af4bd3f3322cbeb88a0224b09df93d5720847f67e10e6651243f08')
lut=np.load(check(old/'idx.npy',pr['idx']))
def build(slot,r):
    s=r['s']
    L=lock['scenes'][s]
    with np.load(check(G/(s+'.npz'),L['hash']))as z:cam=z['X'];native=z['T']
    with np.load(check(N/(s+'.npz'),L['input']))as z:
        a,b=z['xyz'],z['w']
        assert np.array_equal(z['T'],native)
    result={}
    for t in [plans[slot]]:
        u=t['uid'];root=B/t['root']
        folder=B/r['folder']
        report=read(check(folder/'report.json',r['report']))
        meta=read(check(root/'geometry_manifest.json',report['src'][0]))['frames']
        track=next(v for v in read(check(root/'track_manifest.json',t['tracks_sha']))['tracks']if v['track_uid']==u)
        ftr={};fids={}
        with np.load(check(folder/'cache.npz',r['cache']))as z:
            pos=0;y=z['y']
            for h in json.loads(z['metadata'].tobytes()):
                end=pos+h['size'];i=h['frame_index']
                ftr.setdefault(i,[]).append(y[pos:end]);pos=end;fids[i]=h['frame_id']
            assert pos==len(y)
        assert len(fids)==r['valid']<=len(track['observations'])
        def arr(w):return np.load(check(root/w['path'],w['sha256']),mmap_mode='r')
        pairs={};stats=[]
        for obs in track['observations']:
            i=obs['frame_index'];f=obs['frame_id']
            if i not in fids:continue
            assert fids[i]==f
            assert f==obs['frame_id']==meta[i]['frame_id'] and np.array_equal(meta[i]['t_world_from_camera'],cam[i])
            mask=arr(obs['owned_mask'])
            idx=lut[mask]
            src=a[i].reshape(-1,3)[idx];dst=arr(meta[i]['local_raw'])[mask]
            valid=(src[:,2]>0)&(dst[:,2]>0)&np.isfinite(src).all(1)&np.isfinite(dst).all(1)
            seed=stable_seed(0,u+':'+str(i))
            ix=np.random.default_rng(seed).permutation(np.flatnonzero(valid))[:8192]
            world=b[i].reshape(-1,3)[idx[ix]]
            dist=cKDTree(np.vstack(ftr[i])).query(world)[0]
            selected=ix[dist>1e-5*r['poses']['joint'].get(f,r['poses']['framewise'].get(f,{'scale':0.}))['scale']][:4096]
            pairs[str(i)]=np.column_stack((src[selected],dst[selected]))
            stats.append([i,len(idx),len(ix),int((dist==0).sum()),len(selected)])

        return pairs,stats,fids
if __name__=='__main__':
    slot=int(sys.argv[1]);kind=sys.argv[2]
    pred=D/f'{kind}{slot}.json'
    obj=read(pred)
    assert obj['script']==sha(D/'sparse.py') and obj['common']==sha(D/'shared.py')
    r=obj['row'];s,u=r['s'],r['u']
    prev=prior['scenes'][s][u]
    pairs,stats,fids=build(slot,r)
    with np.load(check(P/prev['file'],prev['hash']))as z:
        changed=sum(not np.array_equal(pairs[k],z[k]) for k in pairs)
        if kind=='old':
            assert not changed and set(z.files)==set(pairs) and stats==prev['stats']
            path=P/prev['file']
        else:
            path=D/f'updated{slot}.npz'
            with path.open('xb')as stream:np.savez(stream,**pairs)
    save(D/f'points_{kind}{slot}.json',dict(**header(__file__),slot=slot,wheel=wheel,file=str(path.relative_to(B)),hash=sha(path),
        frames=fids,stats=stats,changed=changed,prev=prev['hash'],source=sha(pred),lock=sha(G/'lock.json')))
    print(s,u,kind,len(stats),changed,flush=True)
