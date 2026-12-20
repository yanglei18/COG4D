#!/bin/bash
set -eo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd -P)
V=/opt/cog4d/round3
dest=$(realpath -m "$1")
first=$2
second=$3
shift 3
[[ $first =~ ^[0-9]$ && $second =~ ^[0-9]$ && $first != "$second" ]]
data=/opt/multi_object
P=/opt/sam3d/bin/python
mkdir -p "$dest/round3/runs" "$dest/round3/inputs"
if (( !$# )); then set -- multi_obj_ball ball pan box_spin multi_obj pyriamid_spin spin; fi
exec 8</tmp/cog4d-multi-object-gpu$first.lock 9</tmp/cog4d-multi-object-gpu$second.lock
flock -n 8 && flock -n 9 || exit 42
nvidia-smi -i "$first,$second" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>300 || $3+0>5 {exit 1} END {if(NR!=2) exit 2}'
for scene in "$@"; do
  case "$scene" in
    multi_obj_ball) version=. ; profile=full_reproducible_completion; tag=v1 ;;
    ball|pan) version=recovery_v2 ; profile=full_reference_recovery; tag=recover ;;
    box_spin|multi_obj|pyriamid_spin|spin) version=dense12 ; profile=full_low_memory; tag=d12 ;;
    *) exit 2 ;;
  esac
  out="$dest/round3/runs/${scene}_$tag"
  input="$dest/round3/inputs/$scene"
  echo "$(date -u) starting $out"
  test "$(df -Pk "$dest" | awk 'END{print $4}')" -gt 22020096
  mkdir "$out"
  (
    trap 'echo $? > "$out/status"' EXIT
    nvidia-smi -i "$first,$second" --query-gpu=index,name,uuid,driver_version --format=csv > "$out/gpu.csv"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    source "$V/runtime_env.sh"
    cd "$out"
    export PYTHONPATH="$V/$version/src:$PYTHONPATH"
    "$P" -B -m cog4d.cli prepare-inputs "$data/$scene/unpacked/unpack_cam_1_sync/color" "$input" --camera-id cam1 --fps 30 --sequence-id "${scene}_cam1_all" --queries-spec "$V/source_map/$scene/queries_spec.json"
    "$SAM4D_MAIN_PYTHON" -B "$D/front.py" "$V" "$scene" "$input" "$version" "$profile"
  ) > "$out/front.log" 2>&1
  echo "$(date -u) completed $out"
done
