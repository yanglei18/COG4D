"""Round5 bottle recovery from the same trial's fresh Pi3X and SAM3 only."""
from pathlib import Path
import sys
from front import read, write, sha, dedup, v1
import recover

assert sha(Path(recover.__file__)) == "00a4b226d4dd3fa92321819f6a974c5e810d21b1b6d1e5e1ed3b6a2d8b06a709"

def foundation_only(*,config,**kwargs):
    assert config.foundation.pipeline.random_seed == 0
    return v1.run_v1(config=config.foundation,**kwargs)

if __name__ == "__main__":
    source = Path(sys.argv[1])
    root = Path.cwd()/"run"
    assert read(source/"full_run_manifest.json")["foundation_sha"] == sha(source/"run_manifest.json")
    recover.run_full = foundation_only
    recover.main()
    objs = read(root/"completion_manifest.json")["objects"]
    assert any(obj["track_uid"]=="track_95779886dbec30018bec" for obj in objs)
    write(root/"full_run_manifest.json",dict(schema_version="g50_foundation_only",
          stage="bottle_recovery",seed=0,profile="full_reference_recovery",
          source=str(source),source_sha=sha(source/"full_run_manifest.json"),
          foundation_sha=sha(root/"run_manifest.json"),script=sha(Path(__file__)),
          deduplicated_bytes=dedup(root)))
