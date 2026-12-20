from dataclasses import fields,is_dataclass,replace
from collections.abc import Mapping
from pathlib import Path
import json,sys
from cog4d.cli import load_full_config
from cog4d.pipeline.full import correspondence_config_hash
d=Path.cwd()
n=int(sys.argv[1])
assert n in (41,42) and d.parent.name==f'goal{n}_20261216'
p=d.parents[1]/'goal19_20261215/package/recovery/installed/share/cog4d/configs'
cfg=load_full_config('full_pi3_area',p)
cfg=replace(cfg,matching=replace(cfg.matching,options={**cfg.matching.options,'observation_batch_size':24}))
expect=json.loads((d/'m10a/report.json').read_bytes())['config']
assert correspondence_config_hash(cfg)==expect
import hashlib
def normalize(value):
    if is_dataclass(value):
        return {f.name:getattr(value,f.name) for f in fields(value)}
    if isinstance(value,Mapping):return dict(value)
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value))
snap=json.dumps(cfg,default=normalize,sort_keys=True)
norm=snap.replace(f'goal{n}_20261216/match','goalXX_20261216/match')
print(n,expect,hashlib.sha256(norm.encode()).hexdigest(),snap.count(f'goal{n}_20261216/match'))
