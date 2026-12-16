"""Wait only for sealed and successfully matched candidate caches."""
from pathlib import Path
import sys,subprocess,time,json
D=Path(__file__).resolve().parent
M=D.parent/'fit'
tasks=[dict(run=True)for i in range(16)]
todo=list(range(16));running={}
start=time.monotonic()
while todo or running:
    for i,t in list(running.items()):
        if t.poll() is None:continue
        print('exit',i,t.returncode,time.ctime(),flush=True)
        del running[i]
    for i in list(todo):
        if len(running)>=3:break
        if tasks[i]['run']:
            flag=M/f'fresh{i}.status'
            if not flag.exists() or flag.read_text().strip()!='0':continue
        status=D/f'fresh{i}.status'
        if not status.exists():
            with (D/f'fresh{i}.log').open('x')as f:
                p=subprocess.Popen(['bash','task.sh',str(i),'fresh'],cwd=D,stdout=f,stderr=subprocess.STDOUT)
                running[i]=p
            print('start',i,p.pid,time.ctime(),flush=True)
        todo.remove(i)
    assert time.monotonic()-start<20000,todo
    time.sleep(5)
assert all((D/f'fresh{i}.status').read_text().strip()=='0' for i in range(16))
print('complete',time.ctime(),flush=True)
