#!/bin/bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd -P)
dest=$(realpath "$1")/goal19_20261215/selection
op=$2
shift 2
P=/opt/sam3d/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $op == prepare ]]; then
    mkdir -p "$(dirname "$dest")"
    mkdir "$dest"
    cd "$dest"
    CUDA_VISIBLE_DEVICES="" "$P" -B "$D/anchors.py" prepare
    sha256sum "$D/anchors.py" "$D/anchors.sh" launch.sh complete.py plan.json selection.json input_*.npy > prepared.sha256
    exit
fi
cd "$dest"
sha256sum -c prepared.sha256
if [[ $op == verify ]]; then
    CUDA_VISIBLE_DEVICES="" "$P" -B "$D/anchors.py" verify
    exit
fi
[[ $op =~ ^[0-9]$ ]]
if (( !$# )); then set -- 2 3 4 5 6 7 8 9; fi
for slot in "$@"; do
    [[ $slot =~ ^[2-9]$ ]]
    tag=batch$slot
    source "$D/proposal_launch.sh"
    proposal_launch "$tag" "$op" "$slot"
done
