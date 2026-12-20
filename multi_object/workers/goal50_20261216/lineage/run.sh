#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
trial=$1
first=$2
second=$3
[[ $trial =~ ^r[123]$ && $first =~ ^[0-9]$ && $second =~ ^[0-9]$ && $first != "$second" ]]
export PYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 5>"$trial/.downstream.lock"
flock -n 5 || exit 42
step() {
    echo "$(date -u) $trial $*"
    /opt/sam3d/bin/python -Bu lineage/downstream.py "$trial" "$@"
}
lane() {
    local gpu=$1 parity=$2 match=$3 fit=$4 slot
    for (( slot=parity; slot<16; slot+=2 )); do
        step "$match" --slot "$slot" --gpu "$gpu"
        step "$fit" --slot "$slot"
    done
}
pair() {
    local a b rc=0
    lane "$first" 0 "$1" "$2" > "$trial/$1.even.log" 2>&1 &
    a=$!
    lane "$second" 1 "$1" "$2" > "$trial/$1.odd.log" 2>&1 &
    b=$!
    wait "$a" || rc=$?
    wait "$b" || rc=$?
    return "$rc"
}
step check-code
step setup
pair anchor-match anchor-fit
step swap
step check
pair match direct
step path
step finish
test -s "$trial/fixed_R.json"
