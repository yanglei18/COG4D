#!/bin/bash
set -eo pipefail
umask 077
D=$(realpath "$1")
first=$2
second=$first
shift 2
V=/opt/cog4d/round3
[[ $first =~ ^[0-9]$ ]]
echo "1397de905a518136e03485b6cc21e27159502b6d7ed1a99514cc503f65640f90  $V/resume_cpu/resume_existing.py"|sha256sum -c -
exec 8</tmp/cog4d-multi-object-gpu$first.lock
flock -n 8 || exit 42
nvidia-smi -i "$first" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>300 || $3+0>5 {exit 1} END {if (NR!=1) exit 2}'
for scene in "$@"; do
  case "$scene" in
    multi_obj_ball) version=. ; tag=v1; cfg=full_reproducible_completion ;;
    ball) version=stream3; tag=recover; cfg=full_reference_recovery ;;
    pan|bottle) version=recovery_v2; tag=recover; cfg=full_reference_recovery ;;
    box_spin|multi_obj|pyriamid_spin|spin) version=dense12; tag=d12; cfg=full_low_memory ;;
    *) exit 2 ;;
  esac
  src="$D/round3/runs/${scene}_$tag"
  if [[ $scene = bottle ]]; then src="$D/round5/shape/bottle"; fi
  out=$src/full
  test "$(cat "$src/status")" = 0
  if test -f "$out/status" && [[ "$(cat "$out/status")" = 0 ]]; then continue; fi
  echo "$(date -u) $out"
  mkdir "$out"
  (
    trap 'echo $? > "$out/status"' EXIT
    source "$V/runtime_env.sh"
    cd "$out"
    export CUDA_VISIBLE_DEVICES=$first PYTHONPATH="$V/$version/src:$PYTHONPATH"
    nvidia-smi -i "$first" --query-gpu=index,name,uuid,driver_version --format=csv > gpu.csv
    "$SAM4D_MAIN_PYTHON" -B "$V/resume_cpu/resume_existing.py" "$src/run" --config-name "$cfg" --config-dir "$V/$version/configs" --output "$out/run"
    test -f "$out/run/full_run_complete.json"
    cmp "$src/run/completion_manifest.json" "$out/run/completion_manifest.json"
    cp -al "$out/run/correspondences" "$out/run/correspondence_manifest.json" "$src/run/"
    sha256sum run/{correspondence_manifest,run_manifest,grounding_manifest,full_run_manifest}.json > receipt.sha256
  ) > "$out/run.log" 2>&1
done
