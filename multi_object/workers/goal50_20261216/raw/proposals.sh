#!/bin/bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd -P)
dest=$(realpath "$1")
stage=$2
op=$3
shift 3
B=/opt/cog4d
P=/opt/sam3d/bin/python
export PYTHONPATH=$B/goal05_20261215/cpu/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
case $stage in
  g06) dest="$dest/goal06_20261215/shape"; builder=setup.py ;;
  g14) dest="$dest/goal14_20261215/completion"; builder=plan.py ;;
  *) exit 2 ;;
esac
if [[ $op == prepare ]]; then
  mkdir -p "$(dirname "$dest")"
  mkdir "$dest"
  cd "$dest"
  "$P" -B "$D/stage.py" "$stage"
  "$P" -B "$builder"
  sha256sum *.py *.json launch.sh > prepared.sha256
  exit
fi
cd "$dest"
sha256sum -c prepared.sha256
if [[ $op == verify ]]; then
  "$P" -B "$D/check.py" "$stage"
  exit
fi
[[ $op =~ ^[0-9]$ ]]
if (( !$# )); then
  if [[ $stage == g06 ]]; then
    set -- pan__pan multi_obj__book multi_obj_ball__book box_spin__box multi_obj_ball__box pyriamid_spin__box spin__box
  else
    set -- 2 3 4 5 6 7 8 9
  fi
fi
for shard in "$@"; do
  if [[ $stage == g06 ]]; then
    tag=$shard
    args=$("$P" -B -c 'import json,sys;print(json.load(open("setup.json"))["calls"][sys.argv[1]]["trials"])' "$tag")
  else
    [[ $shard =~ ^[2-9]$ ]]
    tag=batch$shard
    args=$shard
  fi
  source "$D/proposal_launch.sh"
  proposal_launch "$tag" "$op" "$args"
done
