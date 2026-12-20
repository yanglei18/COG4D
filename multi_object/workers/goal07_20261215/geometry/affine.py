from source import *
import model,platform,scipy
from concurrent.futures import ProcessPoolExecutor
def run(job):
    s,u=job;t=scenes[s][u];v,f,c=read_ascii_mesh_ply(source(s,u,t))
    scale=t['scale']
    seq=[(i,x,R,p)for i,x,R,p in observations(s,u,t) if len(x)>=512]
    train=[r for r in seq if r[0]//10%2==0];valid=[r for r in seq if r[0]//10%2==1]
    rec=dict(s=s,u=u,label=t['label'],mesh=t['mesh_sha256'],train=[r[0]for r in train],valid=[r[0] for r in valid],accepted=False)
    if min(len(train),len(valid))<10:return rec
    x=sample_mesh_surface(v,f,32768,stable_seed(0,u))*scale
    params=model.solve(x[:12288],train)
    y=model.deform(x,params)
    old=model.errors(x[12288:],valid,params[2]);new=model.errors(y[12288:],valid,params[2])
    ea,eb=(np.median(o.sum(1))for o in (old,new))
    wins=int((new.sum(1)<old.sum(1)).sum())
    accept=bool(eb<.95*ea and 3*wins>=2*len(valid))
    rec.update(before=ea,after=eb,wins=wins,d=params[-1].tolist(),A=params[0].tolist(),center=params[1].tolist(),size=params[2],accepted=accept)
    file=D/'affine'/(s+'_'+u+'.ply')
    write_mesh_ply(file,model.deform(v.astype(float)*scale,params)/scale,f,c)
    rec.update(file=file.name,sha256=sha(file))
    print(s,t['label'],len(valid),wins,round(eb/ea,3),accept,np.round(params[-1],3),flush=True)
    return rec
if __name__=='__main__':
    (D/'affine').mkdir()
    with ProcessPoolExecutor(13)as pool:rows=list(pool.map(run,keys))
    output(D/'affine/lock.json',dict(method='affine',bundle=sha(M/'bundle.json'),source=sha(D/'source.py'),script=sha(Path(__file__)),algo=sha(Path(model.__file__)),rows=rows,env=[platform.python_version(),np.__version__,scipy.__version__],seed=0))
