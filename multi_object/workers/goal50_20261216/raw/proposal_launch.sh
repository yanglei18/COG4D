# Run a single shard. The pinned launcher also re-checks the device under flock.
proposal_launch() {
  local tag=$1 gpu=$2 trials=$3 attempt state rc
  [[ "$tag" =~ ^[a-zA-Z0-9_]+$ && "$gpu" =~ ^[0-9]$ ]] || return 2
  if [[ -s $tag.status && $(cat "$tag.status") = 0 && -d $tag ]]; then
    echo "$(date -u) retain $tag pending stage verification"
    return 0
  fi
  if [[ -s $tag.status && ! -e $tag && ! -s $tag.log ]]; then
    rc=$(cat "$tag.status")
    if [[ $rc = 42 ]] || { [[ $rc = 1 && -s $tag.cards ]] &&
      awk -F, 'NF==3 && ($2+0>300 || $3+0>5) {busy=1} END {exit !busy}' "$tag.cards"; }; then
      local previous
      previous=$(mktemp -d ".gpu_reject_${tag}.XXXXXXXX")
      local src
      for src in "$tag".{log,status,cards,device} "$tag"-{tmp,cache,home}; do
        if [[ -e $src ]]; then mv -- "$src" "$previous/"; fi
      done
      echo "$(date -u) archived failed GPU admission in $previous"
    fi
  fi
  [[ ! -e $tag && ! -e $tag.status && ! -e $tag.log ]] || return 34
  for attempt in {1..13}; do
    state=$(nvidia-smi -i "$gpu" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if awk -F, -v gpu="$gpu" 'NF!=3 || $1+0!=gpu || $2!~/^ *[0-9]+ *$/ || $3!~/^ *[0-9]+ *$/ {exit 2} $2+0>300 || $3+0>5 {exit 1} END {if(NR!=1)exit 2}' <<<"$state"; then
      if flock -n "/tmp/cog4d-multi-object-gpu$gpu.lock" true; then
        nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,driver_version --format=csv > "$tag.device"
        bash launch.sh "$tag" "$gpu" full_reproducible_completion "$trials" > "$tag.log" 2>&1
        return $?
      fi
    else
      rc=$?
      if (( rc != 1 )); then return "$rc"; fi
    fi
    echo "$(date -u) $tag waiting for GPU $gpu ($state) attempt=$attempt"
    if (( attempt == 13 )); then return 42; fi
    sleep 5
  done
}
