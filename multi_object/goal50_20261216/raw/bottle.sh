#!/bin/bash
set -eo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd -P)
V=/opt/cog4d/round3
dest=$(realpath "$1")
first=$2
second=$first
[[ $first =~ ^[0-9]$ ]]
src=$dest/round3/runs/pyriamid_spin_d12
test "$(cat "$src/status")" = 0
out=$dest/round5/shape/bottle
mkdir -p "$dest/round5/shape"
exec 8</tmp/cog4d-multi-object-gpu$first.lock
flock -n 8 || exit 42
nvidia-smi -i "$first" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>300 || $3+0>5 {exit 1} END {if (NR!=1) exit 2}'
test "$(df -Pk "$dest" | awk 'END{print $4}')" -gt 22020096
mkdir "$out"
trap 'echo $? > "$out/status"' EXIT
exec > "$out/recovery.log" 2>&1
source "$V/runtime_env.sh"
cd "$out"
export CUDA_VISIBLE_DEVICES=$first PYTHONPATH="$V/recovery_v2/src:$V/recovery_v2:$PYTHONPATH"
nvidia-smi -i "$first" --query-gpu=index,name,uuid,driver_version --format=csv > gpu.csv
date -u
"$SAM4D_MAIN_PYTHON" -B "$D/bottle.py" "$src/run" --config-dir "$V/recovery_v2/configs" --output "$out/run"
date -u
