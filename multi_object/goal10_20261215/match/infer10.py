"""Full-sequence cam1 RGB pointmaps, no reference or depth inputs."""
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
assert mode=='pi3' and __debug__
from pi3.models.pi3 import Pi3
model=Pi3()
model.load_state_dict(load_file(str(w)),strict=True)
model=model.eval().cuda()
source=B/'round3/seven.json'
base=read(B/'goal06_20261215/geometry/pi3/lock.json')
assert base['archive']==sha(source) and base['weight']==ckpt
assert base['model_code']==sha(Path(sys.modules[model.__module__].__file__))
manifest=dict(script=sha(Path(__file__)),model_code=base['model_code'],model=mode,weight=ckpt,archive=sha(source),seed=seed,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,scenes={},size=[672,378],dtype="bfloat16")
import time
for s,info in sorted(read(source)['scenes'].items()):
    root=B/'round3/runs'/info['run']/'run'
    assert info['signal']=='cam1' and sha(root/'full_run_manifest.json')==info['manifest_hash']
    seq=root/'inputs/sequence_manifest.json'; frames=read(seq)['frames']
    assert sha(seq)==base['scenes'][s]['manifest']
    files=[Path(f['rgb_path']) for f in frames]
    for i,p in enumerate(files):
        assert frames[i]['camera_id']=='cam1' and sha(p)==frames[i]['sha256'] and i==frames[i]['frame_index']
    print(s,'start',len(files),flush=True);t=time.time()
    torch.cuda.reset_peak_memory_stats()
    imgs,orig,_,cond=prepare_pi3x_inputs(files,target_size=(672,378),include_images_np=False,return_conditions=True)
    assert not cond and orig==[(1920,1080)]*len(files)
    with torch.inference_mode():
        x,c,T,z=run_pi3x_inference(model,imgs,'cuda',torch.bfloat16)
    assert x.shape==(len(files),378,672,3) and z.shape==x.shape
    path=out/(s+'.npz')
    with path.open('xb') as f:np.savez(f,xyz=x.float().numpy(),conf=c.float().numpy(),w=z.float().numpy(),T=T.float().numpy())
    manifest['scenes'][s]=dict(hash=sha(path),frames=len(files),manifest=sha(seq),peak=torch.cuda.max_memory_allocated(),duration=time.time()-t)
    print(s,x.shape,torch.cuda.max_memory_allocated(),round(time.time()-t,2),flush=True)
    del x,c,T,z,imgs
assert sum(a['frames'] for a in manifest['scenes'].values())==991
with (out/'lock.json').open('x') as f:json.dump(manifest,f,indent=1)
