"""Single-video RGB only. Estimate a common camera-coordinate depth anchor per sequence."""
from pathlib import Path
import sys, json, torch, numpy as np
from cog4d.io.artifacts import sha256_file as sha
from sam4d_pipeline.pi3x.inputs import prepare_pi3x_inputs
from sam4d_pipeline.pi3x.model import load_pi3x_model,run_pi3x_inference
from safetensors.torch import load_file
from PIL import Image
D=Path(__file__).resolve().parent
B=D.parents[1]
mode=sys.argv[1]; out=D/sys.argv[2]
read=lambda p:json.loads(p.read_bytes())
seed=0;torch.manual_seed(seed);np.random.seed(seed)
w=Path('/opt/backend/data/models')/dict(pi3='pi3/model.safetensors',moge='moge2/model.pt',pi3x='pi3/model_pi3x.safetensors')[mode]
ckpt=sha(w)
if mode=='pi3':
    from pi3.models.pi3 import Pi3
    model=Pi3()
    result=model.load_state_dict(load_file(str(w)),strict=True)
    model=model.eval().cuda()
elif mode=='moge':
    from moge.model.v2 import MoGeModel
    model=MoGeModel.from_pretrained(w).eval().cuda()
else:
    assert ckpt=='69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a'
    model=load_pi3x_model(w,'cuda')
source=B/'round3/seven.json'
manifest=dict(script=sha(Path(__file__)),model_code=sha(Path(sys.modules[model.__module__].__file__)),model=mode,weight=ckpt,archive=sha(source),seed=seed,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,scenes={})
for s,info in sorted(read(source)['scenes'].items()):
    root=B/'round3/runs'/info['run']/'run'
    assert info['signal']=='cam1' and sha(root/'full_run_manifest.json')==info['manifest_hash']
    seq=root/'inputs/sequence_manifest.json'; frames=read(seq)['frames']
    ii=np.linspace(0,len(frames)-1,8).round().astype(int).tolist() if mode=='pi3' else [0]
    files=[Path(frames[i]['rgb_path']) for i in ii]
    for i,p in zip(ii,files):
        assert frames[i]['camera_id']=='cam1' and sha(p)==frames[i]['sha256']
    with torch.no_grad():
        if mode=='moge':
            img=torch.from_numpy(np.array(Image.open(files[0]).convert('RGB'))).permute(2,0,1).float().cuda()/255
            r=model.infer(img,force_projection=False,apply_mask=False,use_fp16=False)
            depth=r['depth'].cpu().numpy();K=r['intrinsics'].cpu().numpy()
            row,col=np.indices(depth.shape,dtype='f4')
            uv=np.stack(((col+.5)/depth.shape[1],(row+.5)/depth.shape[0],np.ones_like(depth)),axis=-1)
            xyz=(uv@np.linalg.inv(K).T)*depth[...,None];c=r['mask'].float().cpu().numpy()
            assert np.allclose(xyz[...,2],depth,atol=1e-5,equal_nan=True)
        else:
            imgs,orig,_,cond=prepare_pi3x_inputs(files,target_size=(672,378),include_images_np=False,return_conditions=True)
            assert not cond and orig==[(1920,1080)]*len(ii)
            x,confidence,_,_=run_pi3x_inference(model,imgs,'cuda',torch.bfloat16)
            xyz=x[0].float().numpy(); c=confidence[0].float().numpy()
        path=out/(s+'.npz')
        with path.open('xb') as f:np.savez(f,xyz=xyz,conf=c)
        manifest['scenes'][s]=dict(hash=sha(path),frames=ii,manifest=sha(seq),shape=list(xyz.shape))
        print(s,xyz.shape,np.median(xyz[:,:,2]),np.median(c),flush=True)
with (out/'lock.json').open('x') as f:json.dump(manifest,f,indent=1)
