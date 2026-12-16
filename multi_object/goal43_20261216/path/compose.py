"""Use the exact G42 scene postprocessor with G43 poses."""
from pathlib import Path
import sys,hashlib,time
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
U=D.parents[1]/'goal42_20261216/direct'
assert __debug__ and hashlib.sha256((U/'post.py').read_bytes()).hexdigest()=='f22d577fe2c21099012b4d6392dea828f5be40555b954bc413c1f173f5cf3177'
sys.path.insert(0,str(U))
import post
from post import active,steps,base,align,sha,check,B,header,save,read
assert int((D/'run.status').read_text())==0
lock=read(D/'locked.json')
check(D/'run.py',lock['script'])
check(D/'choice.py',lock['choice'])
def job(s):
    ids=[i for i,t in enumerate(steps['rows'])if t['s']==s]
    assert len(ids)>0
    files={}
    for i in ids:
        file=active(i)/f'pred_fresh{i}.json'
        assert (active(i)/f'fresh{i}.status').read_text().strip()=='0'
        m=read(file)
        check(active(i)/'refit.py',m['script'])
        a=read(active(i).parent/'fit'/f'fresh{i}.json',m['source'])
        check(active(i).parent/'fit'/'solve.py',a['script'])
        r=a['row'];t=steps['rows'][i];q=align['rows'][i]
        assert m['mesh']==r['mesh'] and m['u']==r['u']==t['u']==q['u']
        assert m['s']==r['s']==t['s']==q['s']==s and t['factor']==m['depth']
        assert m['slot']==i==r['slot'] and m['frames'] and m['arm']=='fresh'
        assert m['poses']['joint'].keys()==r['native']['poses']['joint'].keys()
        t.update(cache=r['cache'],points=m['points'])
        q.update(file=str(B/m['path']),mesh=m['mesh'])
        base['rows'][i]=dict(s=s,u=q['u'],cache=r['cache'],points=m['points'],mesh=m['mesh'],poses={'joint':{'dense':m['poses']['joint']}})
        t2=read(D/f'pred{i}.json',lock['files'][i])
        assert t2['mesh']==m['mesh'] and t2['cache']==r['cache'] and t2['points']==m['points']
        assert t2['u']==m['u'] and t2['s']==m['s'] and t2['poses']['path'].keys()==m['poses']['joint'].keys()
        base['rows'][i]['poses']['joint']['dense']=t2['poses']['path']
        files[i]=sha(file)
    if all(base['rows'][i]['poses']['joint']['dense']for i in ids):
        out=post.scene(s)
    else:
        out=[dict(s=s,u=align['rows'][i]['u'],mesh=align['rows'][i]['mesh'],poses=base['rows'][i]['poses']['joint']['dense'],reason='empty_track_fallback') for i in ids]
    for j in out:
        data=next(base['rows'][i]for i in ids if base['rows'][i]['u']==j['u'])
        assert j['poses'].keys()==data['poses']['joint']['dense'].keys()
        assert len({t['scale']for t in j['poses'].values()})<=1
    path=D/f'post_{s}.json'
    save(path,dict(**header(__file__),operator=sha(U/'post.py'),source=sha(D/'locked.json'),files=files,rows=out))
    return s,sha(path)
if __name__=='__main__':
    with ProcessPoolExecutor(7)as pool:
        files=dict(pool.map(job,sorted({t['s']for t in steps['rows']})))
    assert len(files)==7
    save(D/'post.json',dict(**header(__file__),files=files))
    print('done',sha(D/'post.json'))
