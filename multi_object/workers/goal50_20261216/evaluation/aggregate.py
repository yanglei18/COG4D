"""Count all three trials. Compute unrounded macro scores and sample SD."""
from pathlib import Path
from collections import defaultdict
from statistics import fmean,stdev
import json,csv,hashlib,sys,os
D=Path(__file__).resolve().parents[1]
fields=['precision','recall','fscore']
names=['OA_'+i for i in fields]+['SG_'+i for i in fields]
modes=['original','diagnostic','strong_full','base_visible']
config=json.loads((D/'frozen.json').read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def mean(rows):return tuple(map(fmean,zip(*rows,strict=True)))
def write(path,headers,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='')as out:
        w=csv.writer(out);w.writerow(headers);w.writerows(rows)
    os.replace(tmp,path)
def aggregate(data):
    ids=[(a['s'],a['u'],a['oid'],a['i'])for a in data]
    assert len(ids)==1939 and set(ids)==set(map(tuple,config['held_out']))
    scores={}
    for m in modes:
        tracks=defaultdict(list)
        for a in data:
            scores_now=[a[region][k] for region in (m,'sg')for k in fields]
            assert all(0<=v<=1 for v in scores_now)
            tracks[(a['s'],a['oid'],a['u'])].append(scores_now)
        assert len(tracks)==15
        items=defaultdict(list)
        for (s,o,u),v in sorted(tracks.items()):
            items[s].append(mean(v))
            scores[m,s,o]=mean(v)
        assert len(items)==7
        for s,v in items.items():scores[m,s,'ALL']=mean(v)
        scores[m,'ALL','ALL']=mean([mean(v)for v in items.values()])
    return scores
def main():
    output=[];by_group=defaultdict(list);frozen=sha(D/'frozen.json')
    assert frozen=='733094564154edd967e2814b4468b0b7320ce30fa2a1b4a0687127d3d8bccf6c'
    for name in config['repeats']:
        t=D/name;f=t/'evaluation/scores.json'
        if not f.is_file():continue
        d=json.loads(f.read_bytes())
        assert d['run']==name and d['frozen']==frozen and d['reference']==config['reference_sha256']
        assert d['protocol']==config['protocol'] and d['source']==sha(t/'fixed_R.json') and d['script']==sha(D/'evaluation/score.py')
        assert d['alignment']==sha(t/'evaluation/align.json')
        for key,v in aggregate(d['rows']).items():
            m,s,o=key
            rows=[a for a in d['rows']if (s=='ALL'or a['s']==s)and(o=='ALL'or a['oid']==o)]
            output.append([name,*key,len(rows),sum('failure'in a for a in rows),*v])
            by_group[key].append(v)
            if s=='ALL' and m in ('original','diagnostic'):print(name,m,*[round(x,6)for x in v])
    if output:write(D/'scores.csv',['trial','mode','sequence','object','n','failed',*names],output)
    if not output or min(map(len,by_group.values()))!=3:return
    stats=[]
    for key,v in sorted(by_group.items()):
        assert len(v)==3
        for stat,fn in [('mean',fmean),('sample_sd',stdev),('min',min),('max',max)]:
            stats.append([*key,stat,*map(fn,zip(*v))])
        if key[1]=='ALL':
            print(key[0],'OA and SG rounded target',[(round(q[2],4),round(q[5],4))for q in v])
    write(D/'triplicate.csv',['mode','sequence','object','stat',*names],stats)
if __name__=='__main__':main()
