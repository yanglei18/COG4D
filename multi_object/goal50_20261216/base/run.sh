#!/bin/bash
set -eo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd -P)
B=$(realpath "$1")
A=/opt/cog4d
V=$A/round3
P=/opt/sam3d/bin/python
export PYTHONPATH=$A/goal05_20261215/cpu/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$B"
op=$2
shift 2
gpu_start(){
    first=$1
    second=$1
    [[ $first =~ ^[0-9]$ ]]
    exec 8</tmp/cog4d-multi-object-gpu$first.lock
    flock -n 8 || exit 42
    nvidia-smi -i "$first" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>300 || $3+0>5 {exit 1} END {if (NR!=1) exit 2}'
    out=$B/base/$op
    mkdir "$out"
    trap 'echo $? > "$out/status"' EXIT
    nvidia-smi -i "$first" --query-gpu=index,name,uuid,driver_version --format=csv > "$out/gpu.csv"
    source "$V/runtime_env.sh"
    export CUDA_VISIBLE_DEVICES=$first
    cd "$B"
}
case "$op" in
  bind)
    mkdir -p base
    "$P" -B "$D/bind.py" "$B"
    ;;
  book|bottle)
    gpu_start "$1"
    if [[ "$op" == book ]]; then
        cd round7/shape
        "$SAM4D_MAIN_PYTHON" -B complete.py early full_reproducible_completion 0-5-0,0-45-0
        "$SAM4D_MAIN_PYTHON" -B complete.py late full_reproducible_completion 0-65-0,0-85-0
    else
        cd round8/bottle
        "$SAM4D_MAIN_PYTHON" -B complete.py proposals full_reproducible_completion 0-25-0,0-65-0,0-105-0,0-145-0
    fi
    ;;
  shape)
    (cd round6/shape && "$P" -B fit.py)
    sha256sum round6/shape/decision.json | cut -d' ' -f1 > round7/r6.sha
    (cd round7/shape && "$P" -B fit.py)
    (cd round8/bottle && "$P" -B choose_shape.py)
    ;;
  mask)
    for s in pan spin multi_obj; do
        r=$("$P" -B -c 'import sys,json;print(json.load(open("round3/seven.json"))["scenes"][sys.argv[1]]["run"])' "$s")
        "$P" -B -c 'import sys;from pathlib import Path;sys.path.insert(0,"round5/pan");from solve_mask_grounding import solve;solve(Path(sys.argv[1]),Path(sys.argv[2]))' "round3/runs/$r/full/run" "base/mask_$s"
    done
    ;;
  pre|poses|scale)
    if [[ $op == scale ]]; then "$P" -B goal04_20261215/book/fit.py; fi
    "$P" -B "$D/poses.py" "$op"
    ;;
  retry)
    gpu_start "$1"
    cd goal03_20261215/retry
    for i in 0 1 2 3 4; do
        "$SAM4D_MAIN_PYTHON" -B retry.py "retry$i" "$i"
    done
    ;;
  geometry)
    # G06 hashes the imported module files. Use a verified real directory.
    export PYTHONPATH="$B/base/g06_import"
    "$P" -B - "$A"/goal06_20261215/depth/*.whl <<'PY'
from pathlib import Path
import hashlib, importlib, os, sys, zipfile
wheel, = map(Path,sys.argv[1:])
assert hashlib.sha256(wheel.read_bytes()).hexdigest()=="5e998d2bbe21d6f1e99df491f0327aadba563faeb0ba0a051a4727d6db263c34"
dest=Path(os.environ["PYTHONPATH"])
dest.mkdir(exist_ok=True)
with zipfile.ZipFile(wheel) as archive:
    for member in archive.namelist():
        if not member.startswith("cog4d/") or member.endswith("/"):continue
        p=dest/member
        assert p.resolve().is_relative_to(dest)
        p.parent.mkdir(parents=True,exist_ok=True)
        payload=archive.read(member)
        if p.exists():assert p.read_bytes()==payload,p
        else:
            with p.open("xb") as out:out.write(payload)
    importlib.invalidate_caches()
    from cog4d.completion import consensus, multiview, projected, visible
    for module in (consensus,multiview,projected,visible):
        p=Path(module.__file__)
        assert p.is_file() and p.read_bytes()==archive.read(str(p.relative_to(dest))),p
PY
    for p in choose.py project.py; do
        if [[ ! -e goal06_20261215/shape/$p ]]; then ln "base/$p" "goal06_20261215/shape/$p"; fi
        cmp "base/$p" "goal06_20261215/shape/$p"
    done
    "$P" -B goal06_20261215/shape/choose.py
    "$P" -B goal06_20261215/shape/project.py
    "$P" -B "$D/assemble.py" g06
    "$P" -B goal07_20261215/geometry/affine.py
    "$P" -B goal07_20261215/geometry/combine.py
    "$P" -B "$D/assemble.py" g07
    "$P" -B goal08_20261215/geometry/footprint.py
    "$P" -B goal08_20261215/geometry/adaptive.py
    "$P" -B goal08_20261215/geometry/combine8.py balanced footprint adaptive
    "$P" -B "$D/assemble.py" g08
    "$P" -B goal09_20261215/camera/anchor.py
    "$P" -B "$D/assemble.py" g09
    "$P" -B goal10_20261215/fusion/field.py
    ;;
  *) exit 2 ;;
esac
