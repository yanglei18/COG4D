"""Regression only. Never writes scores into r1, r2 or r3."""
import score as ev
import numpy as np,json
B=ev.B
def read(p):return json.loads(p.read_bytes())
plan=read(B/'goal48_20261216/candidate/lock.json')['rows']
uniform=read(B/'goal46_20261216/temporal/simple.json')['rows']
origin=ev.read(ev.base/'align/align.json','d3247a4b1153025e8486dfc66c27687785ab0fb3b43b4c53e795d58d629537c0')['rows']
visible=ev.read(ev.here/'A.json','80d4292ebab9e51db33ffa2f37c8e007ce0e9cb6235d8a8bfb3b23ab482e7953')['rows']
for s in ('ball','pan','multi_obj_ball'):
    ev.index={};ev.poses={};ev.mesh={};ev.surfaces={};ev.transforms={};ev.states={}
    seed=ev.g.stable_seed(0,s+'_cam1_all:static')
    ref=ev.g.deterministic_point_sample(ev.read_point_cloud(ev.root,ev.anchors[s]),10000,seed)
    with np.load(B/f'goal37_20261216/background/{s}.npz')as z:points=z['global0']
    ev.transforms[s,'A','hybrid_global']=ev.g.estimate_proper_similarity(points,ref,ev.p,seed).transform
    q=next(w for w in ev.rec if w['s']==s and w['i']==0)
    for k in ev.keys:
        if k[0]!=s or k[3]!='00000':continue
        _,u,o,f=k
        a=next(w for w in plan if (w['s'],w['u'])==(s,u))
        t=next(w for w in uniform if (w['s'],w['u'])==(s,u))
        post=next(w for w in read(B/f'goal43_20261216/path/post_{s}.json')['rows'] if w['u']==u)
        pose=dict(post['poses'][f],translation=t['translations'][f])
        v=a['variants'].get(a['choice'])
        if v:
            pose.update(v['poses'][f])
            path=ev.check(B/'goal48_20261216/candidate'/v['file'],v['mesh'])
        else:path=ev.check(B/a['path'],a['src'])
        vertices,faces,_=ev.read_ascii_mesh_ply(path)
        ev.mesh[s,u]=(vertices,np.ascontiguousarray(faces,dtype='i4'))
        ev.surfaces[s,u]=ev.g.sample_mesh_surface(vertices,faces,10000,ev.g.stable_seed(0,u+':mesh'))
        ev.poses[s,u]={f:pose};ev.index[s,u]=a
        new=ev.align_one(k)
        old=next(r for r in origin if (r['s'],r['u'],r['i'])==(s,u,0))
        for tag in ('base','strong','sg'):
            assert all(old[tag][j]==new[tag][j]for j in ('precision','recall','fscore')),(s,u,tag)
        ev.states[s,0,o]=new
    out=ev.frame(q)
    for a in out:
        old=next(r for r in visible if (r['s'],r['u'],r['i'])==(s,a['u'],0))
        assert a==old
    print('historical test',s,len(out),'OK',flush=True)
