#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
trial=$1
first=$2
second=$3
[[ $trial =~ ^r[123]$ && $first =~ ^[0-9]$ && $second =~ ^[0-9]$ && $first != "$second" ]]
export PYTHONPATH= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P=/opt/sam3d/bin/python
exec 5>"$trial/.downstream.lock"
flock -n 5 || exit 42
"$P" -B lineage/downstream.py "$trial" setup
lane() {
    local gpu=$1 i
    shift
    for i in "$@"; do
        "$P" -Bu lineage/downstream.py "$trial" raw-match --slot "$i" --gpu "$gpu"
        "$P" -Bu lineage/downstream.py "$trial" raw-fit --slot "$i"
    done
}
lane "$first" 1 9 15 > "$trial/bridge.first.log" 2>&1 &
a=$!
lane "$second" 2 13 > "$trial/bridge.second.log" 2>&1 &
b=$!
rc=0
wait "$a" || rc=$?
wait "$b" || rc=$?
if [[ $rc != 0 ]]; then exit "$rc"; fi
"$P" -Bu bridge/build.py "$trial"
