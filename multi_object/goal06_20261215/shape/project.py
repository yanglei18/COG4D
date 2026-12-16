from choose import *
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame
from cog4d.completion import projected
from dataclasses import asdict
from pathlib import Path
plan=read(D/'choice.json')
out=D/'projection'
assert plan['script']==sha(D/'choose.py') and plan['source']==sha(D/'setup.json')
def compare(tag):
    item=plan['tracks'][tag]
    s,u=item['scene'],item['uid']
    entry=idx['scenes'][s]
    t=read(checked(Q/entry['file'],item['input']))['tracks'][u]
    paths={'base':getmesh(s,t)}
    for name,rec in item['details'].items():
        if 'mesh' in rec:paths[name]=checked(D/tag/(name+'.ply'),rec['mesh'])
    surfaces={m:sample_mesh_surface(*read_ascii_mesh_ply(path)[:2],32768,stable_seed(0,u))*t['scale']for m,path in paths.items()}
    poses={int(i):PoseState(np.array(p['rotation']),np.array(p['translation']))for i,p in t['poses'].items()}
    with np.load(checked(V/s/(u+'.npz'),item['cache']))as z:
        val={i:VisibleFrame(z['x'+str(i)],z['T'+str(i)],(),i)for i in item['validation']}
    assert not set(val).intersection(item['train'])
    decision=projected.select_projected_shape(surfaces,poses,val,anchor='base')
    print(tag,decision,flush=True)
    if decision.selected!='base':
        m=decision.selected
        (out/tag).mkdir()
        (out/tag/(m+'.ply')).hardlink_to(paths[m])
    return tag,dict(item,gate=asdict(decision))
if __name__=='__main__':
    out.mkdir()
    (out/'choose.py').hardlink_to(Path(__file__))
    with ProcessPoolExecutor(7)as pool:rows=dict(pool.map(compare,plan['tracks']))
    with (out/'choice.json').open('x') as f:json.dump(dict(tracks=rows,source=sha(D/'choice.json'),projected=sha(Path(projected.__file__)),script=sha(Path(__file__))),f,indent=1)
