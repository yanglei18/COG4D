"""No scoring, reference cameras, or GT labels in this file."""
from pathlib import Path
import sys,cv2
cv2.setNumThreads(1)
D=Path(__file__).resolve().parent
B=D.parents[1]
P=B/'goal36_20261216'
sys.path.insert(0,str(P/'fit'))
from shared import Z,install,sha,check,read,np,save,plans,selected,header
wheel=install(Z,'2c0584e99babb7e05cfe985b15c96359fe66b859d36734f9c2b1d60f7574e569')
from cog4d.io.mesh import read_ascii_mesh_ply,write_mesh_ply
from cog4d.evaluation.geometry import sample_mesh_surface,stable_seed
from cog4d.grounding.contact_refinement import fit_vessel
src=B/'goal26_20261215/shapes/registered.json'
reg=read(src,'c84c0f5dd8a870bb993a20ac0a2101e169fc0e53d7716cf5292c2acf7c6cb84e')
st=read(P/'stages/steps.json','ddc13d4e5e0e6084cdb008bce8150bd8bdc62b056af9255f0412d6fce091111d')
Q=B/'goal08_20261215/geometry/samples'
contour=read(Q/'inputs.json','d9cfd82e14f603786494ac07bde5810e3bdf57117ddc607a5a5a53aa99fcca2d')
history={(t['s'],t['u']):t for t in selected['rows'] if t['model']=='history'}
alt={(t['s'],t['u']):t for t in st['rows']}
def entries():
    for r in reg['rows']:
        s,u=r['s'],r['u']
        for model,t,poses in [('history',history[s,u],r['poses']),('rematch',alt[s,u],alt[s,u]['poses']['joint']['scaled'])]:
            info=dict(model=model,s=s,u=u,path=t['path'],mesh=t['mesh'],n=len(poses))
            if not poses:yield r,info,None;continue
            scale,={p['scale'] for p in poses.values()}
            v,f,col=read_ascii_mesh_ply(check(B/t['path'],t['mesh']))
            x=sample_mesh_surface(v,f,65536,stable_seed(0,u))*scale
            vessel=fit_vessel(x)
            yield r,info,(poses,scale,v,f,col,x,vessel) if vessel else None
def observations(r):
    s,u=r['s'],r['u']
    t=next(t for t in plans if t['scene']==s and t['uid']==u);root=B/t['root']
    tr=next(x for x in read(root/'track_manifest.json',t['tracks_sha'])['tracks']if x['track_uid']==u)
    frames=read(root/'inputs/sequence_manifest.json')['frames']
    spec=next(t for t in contour['rows']if (t['s'],t['u'])==(s,u))
    with np.load(check(Q/spec['file'],spec['sha256']))as cam:K=cam['K']
    for o in tr['observations']:
        i=o['frame_index'];meta=frames[i]
        assert meta['camera_id']=='cam1' and meta['frame_id']==o['frame_id']
        w=o['owned_mask'];mask=np.load(check(root/w['path'],w['sha256']))
        img=cv2.imread(str(check(Path(meta['rgb_path']),meta['sha256'])))
        assert img.shape==(1080,1920,3) and mask.shape==img.shape[:2]
        yield i,img,mask,K,[meta['sha256'],w['sha256']]
if __name__=='__main__':
    for r,t,b in entries():
        if b is None:continue
        ps,scale,v,f,col,x,fit=b;R=fit.diameter/2
        loc=(x-fit.center)@fit.axes/R
        print(t,fit.height/R,np.percentile(loc,[0.2,99.8],axis=0))
        i,img,mask,K,h=next(observations(r))
        print(K,img.shape,mask.shape,mask.sum(),h)
