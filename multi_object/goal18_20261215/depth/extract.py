"""Measure depth disagreement only on cam1 RGB foreground using frozen prediction masks."""
from pathlib import Path
import cv2, numpy as np, torch, json, sys
from PIL import Image
W=next((Path(__file__).resolve().parents[2]/'goal17_20261215/package').glob("*.whl"))
sys.path.insert(0,str(W))
from cog4d.grounding import depth_consensus as core
assert str(W) in core.__file__
from cog4d.io.artifacts import safe_artifact_path,sha256_file as sha
from cog4d.contracts import SequenceManifest,json_sha256
from moge.model.v2 import MoGeModel
from sam4d_pipeline.pi3x.inputs import prepare_pi3x_inputs
from sam4d_pipeline.pi3x.model import load_pi3x_model,run_pi3x_inference
D=Path(__file__).resolve().parent; B=D.parents[1]; G=B/'goal06_20261215/geometry'
cv2.setNumThreads(1);torch.set_num_threads(3);torch.manual_seed(0);np.random.seed(0)
mode=sys.argv[1];out=D/sys.argv[2]
read=lambda p:json.loads(p.read_bytes())
w=Path('/opt/backend/data/models')/dict(independent='moge2/model.pt',pi3x='pi3/model_pi3x.safetensors')[mode]
base=read(G/mode/'lock.json'); assert base['weight']==sha(w)
model=MoGeModel.from_pretrained(w).eval().cuda() if mode=='independent' else load_pi3x_model(w,'cuda')
assert sha(Path(sys.modules[model.__module__].__file__))==base['model_code']
prev=B/'goal06_20261215/depth'/mode/'lock.json'
ref=read(prev)
P=B/'goal10_20261215/match/native'
assert sha(P/'lock.json')=='65f19aab10d2db712844c5b2251a34954e20ec986abde729f376235daca9958f'
manifest=read(P/'lock.json')
idx=torch.nn.functional.interpolate(torch.arange(378*672,dtype=torch.float32).view(1,1,378,672),size=(1080,1920),mode='nearest')[0,0].numpy().astype(int)
assert manifest['model']=='pi3' and manifest['seed']==0
assert sha(W)==sys.argv[3]
src=B/'round3/seven.json';assert sha(src)==base['archive']
record=dict(script=sha(Path(__file__)),mode=mode,seed=0,model=sha(G/mode/'lock.json'),GPU=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,records={})
for s,info in sorted(read(src)['scenes'].items()):
    root=B/'round3/runs'/info['run']/'run'
    assert sha(root/'full_run_manifest.json')==info['manifest_hash'] and info['signal']=='cam1'
    def checked(f):
        path=safe_artifact_path(root,f['path']);assert sha(path)==f['sha256']
        return path
    def load(f):return np.load(checked(f),allow_pickle=False)
    split=read(checked(read(checked(read(root/'full_run_manifest.json')['foundation_run_manifest']))['decomposition_manifest']))
    geometry=read(checked(split['geometry_manifest']))
    tracks=read(checked(split['track_manifest']))['tracks']
    inp=root/'inputs/sequence_manifest.json'
    assert sha(inp)==base['scenes'][s]['manifest'] and json_sha256(SequenceManifest.read_json(inp))==geometry['input_manifest_sha256']
    seq=read(inp)['frames']; masks={t['track_uid']:{o['frame_index']:o['owned_mask']for o in t['observations']if o.get('owned_mask')} for t in tracks}
    entry=manifest['scenes'][s]
    src_np=P/(s+'.npz')
    assert entry['manifest']==sha(inp) and entry['hash']==sha(src_np)
    with np.load(src_np) as z:depths=z['xyz'][...,2].copy()
    assert depths.shape==(len(seq),378,672)
    items=[]
    for i in range(0,len(seq),10):
        rgb=Path(seq[i]['rgb_path'])
        assert seq[i]['camera_id']=='cam1' and sha(rgb)==seq[i]['sha256']
        with torch.no_grad():
            if mode=='independent':
                img=torch.from_numpy(np.array(Image.open(rgb).convert('RGB'))).permute(2,0,1).float().cuda()/255
                depth=model.infer(img,force_projection=False,apply_mask=False,use_fp16=False)['depth'].cpu().numpy()
            else:
                x,orig,_,cond=prepare_pi3x_inputs([rgb],target_size=(672,378),include_images_np=False,return_conditions=True)
                assert orig==[(1920,1080)] and not cond
                y,_,_,_=run_pi3x_inference(model,x,'cuda',torch.bfloat16)
                depth=cv2.resize(y[0,:,:,2].float().numpy(),(1920,1080),interpolation=cv2.INTER_NEAREST)
        assert depth.shape==(1080,1920)
        raw=depths[i].ravel()[idx]
        background=~load(split['frames'][i]['background_exclusion'])
        good=(depth>0)&np.isfinite(depth)&(raw>0)&np.isfinite(raw)
        keep=background&good
        assert keep.sum()>len(raw.ravel())*.5
        ratio=np.median(raw[keep]/depth[keep])
        target={}
        for u,d in masks.items():
            if i not in d:continue
            mask=load(d[i])
            delta=core.measure_depth_delta(raw,depth,background,mask)
            if delta is None:continue
            obj=mask&good
            dist=np.log(depth[obj]*ratio/raw[obj])
            target[u]=dict(n=int(obj.sum()),mask=d[i]['sha256'],log_delta=delta,mad=float(np.median(abs(dist-np.median(dist)))))
        items.append(dict(i=i,ratio=float(ratio),rgb=seq[i]['sha256'],points=entry['hash'],background=split['frames'][i]['background_exclusion']['sha256'],tracks=target))
    for a,b in zip(items,ref['records'][s],strict=True):
        assert all(a[k]==b[k]for k in ('i','rgb','background'))
        assert a['tracks'].keys()==b['tracks'].keys()
        for u in a['tracks']: assert a['tracks'][u]['mask']==b['tracks'][u]['mask']
    del depths
    record['records'][s]=items
    with (out/(s+'.json')).open('x')as f:json.dump(items,f,indent=1,allow_nan=False)
    print(s,len(items),flush=True)
record['wheel']=sha(W)
record['original']=sha(prev);record['native']=sha(P/'lock.json')
print('Verified 102 RGB inputs per model using wheel',sha(W),flush=True)
with (out/'lock.json').open('x')as f:json.dump(record,f,allow_nan=False,indent=1)
