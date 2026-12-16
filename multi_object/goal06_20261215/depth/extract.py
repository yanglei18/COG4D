"""Measure depth disagreement only on cam1 RGB foreground using frozen prediction masks."""
from pathlib import Path
import cv2, numpy as np, torch, json, sys
from PIL import Image
from cog4d.io.artifacts import safe_artifact_path,sha256_file as sha
from cog4d.contracts import SequenceManifest,json_sha256
from moge.model.v2 import MoGeModel
from sam4d_pipeline.pi3x.inputs import prepare_pi3x_inputs
from sam4d_pipeline.pi3x.model import load_pi3x_model,run_pi3x_inference
D=Path(__file__).resolve().parent; B=D.parents[1]; G=D.parent/'geometry'
cv2.setNumThreads(1);torch.set_num_threads(3);torch.manual_seed(0);np.random.seed(0)
mode=sys.argv[1];out=D/sys.argv[2]
read=lambda p:json.loads(p.read_bytes())
w=Path('/opt/backend/data/models')/dict(independent='moge2/model.pt',pi3x='pi3/model_pi3x.safetensors')[mode]
base=read(G/mode/'lock.json'); assert base['weight']==sha(w)
model=MoGeModel.from_pretrained(w).eval().cuda() if mode=='independent' else load_pi3x_model(w,'cuda')
assert sha(Path(sys.modules[model.__module__].__file__))==base['model_code']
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
        raw=load(geometry['frames'][i]['local_raw'])[:,:,2]
        good=(depth>0)&np.isfinite(depth)&(raw>0)&np.isfinite(raw)
        keep=~load(split['frames'][i]['background_exclusion'])&good
        assert keep.sum()>len(raw.ravel())*.5
        ratio=np.median(raw[keep]/depth[keep])
        target={}
        for u,d in masks.items():
            if i not in d:continue
            obj=load(d[i])&good
            if obj.sum()<512:continue
            dist=np.log(depth[obj]*ratio/raw[obj])
            target[u]=dict(n=int(obj.sum()),mask=d[i]['sha256'],log_delta=float(np.median(dist)),mad=float(np.median(abs(dist-np.median(dist)))))
        items.append(dict(i=i,ratio=float(ratio),rgb=seq[i]['sha256'],points=geometry['frames'][i]['local_raw']['sha256'],background=split['frames'][i]['background_exclusion']['sha256'],tracks=target))
    record['records'][s]=items
    with (out/(s+'.json')).open('x')as f:json.dump(items,f,indent=1,allow_nan=False)
    print(s,len(items),flush=True)
with (out/'lock.json').open('x')as f:json.dump(record,f,allow_nan=False,indent=1)
