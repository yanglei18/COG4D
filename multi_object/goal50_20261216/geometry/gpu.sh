#!/bin/bash
set -euo pipefail
umask 077
GPU=$1
mode=$2
name=$3
script=$4
wheel=$5
shift 5
[[ "$GPU" =~ ^[0-9]$ ]] || exit 35
R=/opt/cog4d/mo90/SAM4D
test ! -e "$name"
exec 8</tmp/cog4d-multi-object-gpu${GPU}.lock
for attempt in {1..13}; do
  reason="locked"
  if flock -n 8; then
    state=$(nvidia-smi -i "$GPU" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if awk -F, -v want="$GPU" 'NF!=3 || $1+0!=want || $2!~/^ *[0-9]+ *$/ || $3!~/^ *[0-9]+ *$/ {exit 2} $2+0>300 || $3+0>5 {exit 1} END {if (NR!=1) exit 2}' <<<"$state"; then
      break
    else
      rc=$?
    fi
    flock -u 8
    if (( rc != 1 )); then echo "Invalid GPU reading: $state"; exit "$rc"; fi
    reason="busy ($state)"
  fi
  echo "$(date -u) $name GPU $GPU $reason attempt=$attempt"
  if (( attempt == 13 )); then exit 42; fi
  sleep 5
done
mkdir "$name" "$name/home" "$name/cache" "$name/tmp"
export HOME=$PWD/$name/home TMPDIR=$PWD/$name/tmp XDG_CACHE_HOME=$PWD/$name/cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$R/MoGe:$R:$R/Pi3:$wheel
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset LD_LIBRARY_PATH
trap 'echo $? > "$name/status"' EXIT
nvidia-smi -i "$GPU" --query-gpu=index,name,driver_version,uuid --format=csv > "$name/device.csv"
/opt/sam3d/bin/python -B -u "$script" "$mode" "$name" "$@" >"$name/run.log" 2>&1
