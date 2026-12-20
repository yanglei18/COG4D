#!/bin/bash
# One fresh Multi-Object trial. No reference data or GPU scheduler is needed.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
[[ $(pwd -P) == /opt/cog4d ]] || { echo "Mount multi_object at /opt/cog4d"; exit 2; }
[[ $# -eq 1 && $1 =~ ^r[123]$ ]] || { echo "Usage: bash predict.sh r1"; exit 2; }
trial=$1
[[ ! -e goal50_20261216/$trial ]] || { echo "Trial directory already exists"; exit 2; }
unset PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
source ./env.sh
"$SAM4D_SAM3D_PYTHON" -B check.py --inputs /opt/multi_object
for program in flock sha256sum nvidia-smi; do command -v "$program" >/dev/null; done
for item in "$SAM4D_MAIN_PYTHON" "$SAM4D_SAM3D_PYTHON" "$SAM4D_PI3X_CKPT" "$SAM4D_SAM3_CKPT" "$SAM4D_MAST3R_CKPT" \
    "$SAM4D_MODEL_ROOT/pi3/model.safetensors" "$SAM4D_MODEL_ROOT/moge2/model.pt" \
    mo90/SAM4D/{sam4d_pipeline,MoGe,Pi3,sam3,sam-3d-objects} mo90/mast3r/dust3r; do
    test -e "$item" || { echo "Missing $item"; exit 2; }
done
while read -r item; do test -s "$item" || { echo "Missing $item"; exit 2; }; done < <(awk '/_path: \/opt\// { print $2 }' sam3d_config_no_moge.yaml)
for gpu in 0 1; do
    lock="/tmp/cog4d-multi-object-gpu$gpu.lock"
    [[ -f "$lock" ]] || (set -C; : > "$lock")
done
cd goal50_20261216
mkdir "$trial"
for scene in multi_obj_ball ball pan box_spin multi_obj pyriamid_spin spin; do
    bash raw/start.sh "$PWD/$trial" 0 1 "$scene"
done
bash run_after.sh "$trial" 2>&1 | tee "$trial/predictions.log"
sha256sum -c "$trial/predictions.done"
echo "Prediction manifest: $PWD/$trial/fixed_R.json"
