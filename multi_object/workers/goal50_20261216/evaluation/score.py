"""Independent G50 scoring. Only new predictions, frozen catalogs, and hashed code."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,sys,ctypes,time
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parents[1]
B=D.parent
base=B/'goal49_20261216'
here=base/'visibility'
def sha(f):
    with f.open('rb')as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def check(f,h):
    if sha(f)!=h:raise ValueError(f)
    return f
def read(f,h):return json.loads(check(f,h).read_bytes())
def save(f,data):
    with f.open('x')as out:json.dump(data,out,allow_nan=False)
cfg=read(D/'frozen.json','733094564154edd967e2814b4468b0b7320ce30fa2a1b4a0687127d3d8bccf6c')
whl=check(next((B/'goal22_20261215/package').glob('*.whl')),'f195c08b0fbc5d21aece9c87433c2ff13a60ad8f1de85232eeb813fc110a4070')
kernel=B/'goal39_20261216/testfast/fast.py'
check(kernel,cfg['files'][str(kernel.relative_to(B))])
check(here/'zbuffer_visibility.py','c888f6ffadbbedd61c93053fe2cc775b1de7d5bfcc1fc84a32ac618c2ddcb981')
sys.path[:0]=[str(whl),str(kernel.parent),str(here)]
import fast
from zbuffer_visibility import zbuffer_support
from cog4d.evaluation import geometry as g
from cog4d.evaluation.pipeline import _scene_object_points
from cog4d.evaluation.artifacts import read_point_cloud
from cog4d.contracts import EvaluationGroundTruthManifest,EvaluationProtocol
from cog4d.io import read_ascii_mesh_ply
cv2.setNumThreads(1)
p=EvaluationProtocol.from_dict(cfg['protocol'])
root=B/'goal23_20261215/paired/COG4D-Multi-Object-pseudoGT-v0.1/A'
cat=EvaluationGroundTruthManifest.read_json(check(root/'gt_manifest.json',cfg['reference_sha256']))
tags={};anchors={}
for seq in cat.sequences:
    s=seq.sequence_id.removesuffix('_cam1_all')
    anchors[s]=seq.static_anchor
    mapping={a.object_id:a.predicted_track_uid for a in seq.associations}
    for obj in seq.objects:
        for ob in obj.observations:
            assert ob.frame_id==f'{ob.frame_index:05d}'
            tags[s,mapping[obj.object_id],obj.object_id,ob.frame_id]=ob.point_cloud
keys=sorted(tags)
assert len(tags)==1939 and {(s,u,o,int(i))for s,u,o,i in tags}==set(map(tuple,cfg['held_out']))
def refpoints(key,b,label):
    assert b=='A'
    return g.deterministic_point_sample(read_point_cloud(root,tags[key]),10000,g.stable_seed(0,label+':gt'))
def scene(points,q):
    return _scene_object_points(points,q['scale'],q['rotation'],q['translation'])
def bind():
    align=check(base/'align/align.py','ca04338a5466d6baf347219eff87aad658935567b8d98d39032e83a20ec06488').read_text()
    vis=check(here/'run.py','313eeb039a246ef5d0954c6009b85ee91bbe3ac726c4b3af7d6175555a3cacc5').read_text()
    z=align[align.index('def basis'):align.index("if __name__")]
    z=z[:z.index('    q=dict(')]+"""    arm=index[s,u]['choice']
    q=poses[s,u][i]
    points=surfaces[s,u]
"""+z[z.index('    x=scene(points,q)'):]
    z='\n'.join(line for line in z.splitlines()if 'expect['not in line)+'\n'
    assert 'lookup'not in z and 'expect['not in z
    z+=vis[vis.index('R=B/'):vis.index('mesh={}')]+vis[vis.index('def z_test'):vis.index("if __name__")]
    z=z[:z.index('        q=dict(poses')]+"""        if 'failure' in r:
            continue
        q=poses[su][f]
        points=surfaces[su]
"""+z[z.index('        vv,ff=mesh[su]'):]
    # The two fit kernels and z-buffer are byte-pinned. Replace the data adapters only.
    exec(compile(z,'G49-A-locked-score','exec'),globals())
refname='A'
bind()
assert len(obs)==1939 and len(rec)==991
zero=dict(precision=0.,recall=0.,fscore=0.)
def initialize(t):
    global poses,mesh,index,transforms,surfaces
    poses={};mesh={};index={};transforms={};surfaces={}
    src=t/'fixed_R.json'
    data=json.loads(src.read_bytes())
    assert data['stage']=='G43+guided_to_fixed_R'
    for r in data['rows']:
        s,u=r['s'],r['u'];k=s,u
        f=(t/r['path']).resolve()
        assert f.is_relative_to(t) and k not in poses
        v,h,_=read_ascii_mesh_ply(check(f,r['mesh']))
        mesh[k]=v,np.ascontiguousarray(h,dtype='i4')
        surfaces[k]=g.sample_mesh_surface(v,h,10000,g.stable_seed(0,u+':mesh'))
        poses[k]={f'{int(i):05d}':q for i,q in r['poses'].items()}
        index[k]=r
    folder=t/'goal18_20261215/depth'
    records=json.loads((folder/'lock.json').read_bytes())['scenes']
    for s,anchor in anchors.items():
        seed=g.stable_seed(0,s+'_cam1_all:static')
        ref=g.deterministic_point_sample(read_point_cloud(root,anchor),10000,seed)
        with np.load(check(folder/(s+'.npz'),records[s]['hash']))as z:x=z['hybrid_global']
        assert x.shape==ref.shape==(10000,3)
        transforms[s,'A','hybrid_global']=g.estimate_proper_similarity(x,ref,p,seed).transform
def align_one(k):
    s,u,o,i=k
    if i not in poses.get((s,u),{}):
        return dict(s=s,u=u,oid=o,i=int(i),sg=zero,failure='missing_prediction')
    try:return task(k)
    except np.linalg.LinAlgError as err:
        label=f'{s}_cam1_all:{o}:{i}'
        y=refpoints(k,'A',label)
        x=scene(surfaces[s,u],poses[s,u][i])
        sg=fast.surface_metrics(g.apply_similarity(x,transforms[s,'A','hybrid_global']),y,p.sg_threshold_m,p.nn_chunk_size).to_dict()
        return dict(s=s,u=u,oid=o,i=int(i),sg=sg,failure='OA_alignment_failed: '+str(err))
def score(t):
    global states
    initialize(t)
    directory=t/'evaluation';directory.mkdir(exist_ok=True)
    start=time.monotonic()
    with ProcessPoolExecutor(12) as pool:
        rows=[]
        for j,r in enumerate(pool.map(align_one,keys),1):
            rows.append(r)
            if j%100==0 or j in (1,1939): print('fit',j,round(time.monotonic()-start,1),flush=True)
    states={(r['s'],r['i'],r['oid']):r for r in rows}
    assert set(states)==set(obs) and len(rows)==1939
    save(directory/'align.json',dict(rows=rows,transforms={s:v.to_dict()for (s,b,arm),v in transforms.items()}))
    with ProcessPoolExecutor(12) as pool:
        visible={}
        for part in pool.map(frame,rec):
            for r in part:visible[r['s'],r['i'],r['oid']]=r
    assert set(visible)=={k for k,v in states.items()if 'failure' not in v}
    out=[]
    for key,r in states.items():
        row={k:r[k]for k in ['s','i','u','oid','sg']}
        if 'failure'in r:row.update(failure=r['failure'],original=zero,diagnostic=zero,strong_full=zero,base_visible=zero)
        else:
            w=visible[key]
            row.update(original=w['base']['full'],diagnostic=w['strong']['visible'],strong_full=w['strong']['full'],
                       base_visible=w['base']['visible'],n_visible=w['strong']['n_visible'])
        out.append(row)
    save(directory/'scores.json',dict(rows=out,run=t.name,reference=cfg['reference_sha256'],protocol=p.to_dict(),
        frozen=sha(D/'frozen.json'),script=sha(Path(__file__)),source=sha(t/'fixed_R.json'),alignment=sha(directory/'align.json')))
    print('scored',len(out),sha(directory/'scores.json'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        print('reference',len(keys),'observations',len(rec),'frames',len(anchors),'scenes',refpoints(keys[0],'A','check').shape)
    else:
        assert sys.argv[1]in cfg['repeats']
        score(D/sys.argv[1])
