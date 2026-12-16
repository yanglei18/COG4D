"""Run contact/scale adjustments only when every track for this scene is ready."""
import sys,json,time,subprocess,pathlib,hashlib
from collections import defaultdict
D=pathlib.Path(__file__).resolve().parent
p=D.parents[1]/'goal37_20261216/swap/plan.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='d97995b07951978e3e1dd7345cff12d83a9a104e65c2c0c2542b8405b2b1c0ec'
todo=defaultdict(list)
for q in json.loads(p.read_bytes())['rows']:todo[q['s']].append(q['i'])
def passed(f):
    return f.exists() and f.read_text().strip()=='0'
start=time.monotonic()
while todo:
    assert time.monotonic()-start<14000
    for s,ids in list(todo.items()):
        if not all(passed(D/f'fresh{i}.status')for i in ids):continue
        if not (D/f'post_{s}.status').exists():
            print(s,ids,time.ctime(),flush=True)
            with (D/f'post_{s}.log').open('x')as out:
                r=subprocess.run(['bash','post.sh',s],cwd=D,stdout=out,stderr=subprocess.STDOUT)
                print(s,r.returncode,time.ctime(),flush=True)
        del todo[s]
    if todo:time.sleep(5)
assert all(passed(D/f'post_{q["s"]}.status') for q in json.loads(p.read_bytes())['rows'])
print('complete',time.ctime(),flush=True)
