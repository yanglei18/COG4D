#!/bin/bash
# Resume only at verified boundaries. No imported geometry or fitted poses.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
D=$PWD
t=$1
[[ $t =~ ^r[123]$ ]]
T=$D/$t
P=/opt/sam3d/bin/python
exec 7>"$T/.chain.lock"
flock -n 7 || exit 42
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH= CUDA_VISIBLE_DEVICES=
export TMPDIR="$T/scratch" HOME="$T/home" XDG_CACHE_HOME="$T/cache"
mkdir -p "$T"/{scratch,home,cache,steps}
echo $$ >"$T/chain.pid"
echo "733094564154edd967e2814b4468b0b7320ce30fa2a1b4a0687127d3d8bccf6c  frozen.json"|sha256sum -c -
sha256sum --quiet -c drivers.sha256
trap 'rc=$?; echo "$(date -u) $t exit $rc"' EXIT
stamp(){
  local name=$1
  shift
  if test -s "$T/steps/$name.ok";then return 0;fi
  test "$(df -Pk .|awk 'END{print $4}')" -gt 18874368
  echo "$(date -u) $t $name"
  echo "$(date -u) command $*" >> "$T/steps/$name.log"
  local rc
  set +e
  (set -e; "$@") >>"$T/steps/$name.log" 2>&1
  rc=$?
  set -e
  if ((rc)); then
    echo "$(date -u) $t $name failed rc=$rc" | tee -a "$T/steps/$name.log"
    return "$rc"
  fi
  date -u > "$T/steps/$name.ok"
}
paired(){
  local a b rc=0
  "$1" & a=$!
  "$2" & b=$!
  wait "$a" || rc=$?
  wait "$b" || rc=$?
  return "$rc"
}
g6=$T/goal06_20261215
g10=$T/goal10_20261215
g17=$T/goal17_20261215
g18=$T/goal18_20261215
g14=$T/goal14_20261215
w6=$g6/depth/cog4d-0.1.0-py3-none-any.whl
w9=$T/goal09_20261215/package/final/cog4d-0.1.0-py3-none-any.whl
w17=$g17/package/cog4d-0.1.0-py3-none-any.whl
gpu(){ local path=$1;shift;(cd "$path";bash "$D/geometry/gpu.sh" "$@"); }
init(){
  bash base/run.sh "$t" bind
  if [[ ! -f $T/geometry_input.json ]]; then "$P" geometry/setup.py "$t" input;fi
  "$P" geometry/history.py "$t" prepare
}
stamp init init
warm7(){ stamp recovery bash raw/bottle.sh "$T" 0;stamp extra-bottle bash base/run.sh "$t" bottle 0; }
warm8(){ stamp extra-book bash base/run.sh "$t" book 1; }
paired warm7 warm8
stamp g06-prepare bash raw/proposals.sh "$t" g06 prepare
stamp g14-prepare bash raw/proposals.sh "$t" g14 prepare
match7(){ stamp matches7 bash geometry/match.sh "$t" 0 multi_obj_ball spin pyriamid_spin ball; }
match8(){ stamp matches8 bash geometry/match.sh "$t" 1 box_spin multi_obj pan bottle; }
paired match7 match8
priors(){
  stamp shape bash base/run.sh "$t" shape
  stamp mask bash base/run.sh "$t" mask
  stamp pre bash base/run.sh "$t" pre
}
priors & prior=$!
calc7(){
  stamp pi3 gpu "$g6/geometry" 0 pi3 pi3 infer.py "$w9"
  stamp native gpu "$g10/match" 0 pi3 native infer10.py "$w9"
  stamp native-pin "$P" geometry/setup.py "$t" native
  stamp native-prep "$P" "$g17/rebuild/prepare.py"
}
calc8(){
  stamp mono gpu "$g6/geometry" 1 moge independent mono.py "$w9"
  stamp pi3x gpu "$g6/geometry" 1 pi3x pi3x infer.py "$w9"
  stamp depth6-moge gpu "$g6/depth" 1 independent independent extract.py "$w6"
  stamp depth6-pi3x gpu "$g6/depth" 1 pi3x pi3x extract.py "$w6"
}
paired calc7 calc8
wait "$prior"
d7(){
  stamp depth18-moge gpu "$g18/depth" 0 independent moge extract.py "$w17" "$(sha256sum "$w17"|cut -d' ' -f1)"
  stamp retry bash base/run.sh "$t" retry 0
}
d8(){ stamp depth18-pi3x gpu "$g18/depth" 1 pi3x pi3x extract.py "$w17" "$(sha256sum "$w17"|cut -d' ' -f1)"; }
paired d7 d8
cpu(){
  stamp poses bash base/run.sh "$t" poses
  stamp scale bash base/run.sh "$t" scale
  stamp contours "$P" geometry/bind.py "$t" samples
  stamp depths "$P" geometry/bind.py "$t" depth
  stamp compact-native "$P" geometry/dedupe.py "$g10/match/native" "$g17/rebuild" "$g6/geometry"
}
cpu & cpupid=$!
pro7(){
  stamp proposals6 bash raw/proposals.sh "$t" g06 0
  stamp proposals14-first bash raw/proposals.sh "$t" g14 0 2 3
}
pro8(){ stamp proposals14-second bash raw/proposals.sh "$t" g14 1 4 5 6 7 8 9; }
paired pro7 pro8
stamp g06-verify bash raw/proposals.sh "$t" g06 verify
stamp g14-verify bash raw/proposals.sh "$t" g14 verify
wait "$cpupid"
history(){
  stamp geometry bash base/run.sh "$t" geometry
  stamp handles "$P" "$T/goal11_20261215/shape/predict.py"
  stamp body "$P" "$T/goal12_20261215/body/fit.py"
  stamp section "$P" "$T/goal13_20261215/shape/section.py"
  stamp select "$P" "$g14/selection/choose.py"
  stamp field "$P" "$g14/transfer_field/choose.py"
  stamp transfer "$P" "$g14/transfer_full/choose.py"
  stamp history "$P" geometry/history.py "$t" assemble
}
history & his=$!
stamp anchor-prepare bash raw/anchors.sh "$t" prepare
anc7(){ stamp anchor7 bash raw/anchors.sh "$t" 0 2 3 4 5; }
anc8(){ stamp anchor8 bash raw/anchors.sh "$t" 1 6 7 8 9; }
paired anc7 anc8
stamp anchor-verify bash raw/anchors.sh "$t" verify
wait "$his"
stamp bridge bash bridge/run.sh "$t" 0 1
stamp solve bash lineage/run.sh "$t" 0 1
test -s "$T/fixed_R.json"
sha256sum "$T/fixed_R.json" >"$T/predictions.done"
