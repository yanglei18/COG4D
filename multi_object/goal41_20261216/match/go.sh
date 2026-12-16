#!/bin/bash
set -eo pipefail
umask 077
R=/opt/cog4d/mo90
V="$R/../goal41_20261216/match"
cd /opt/backend
source /opt/cog4d/env.sh
cd "$V"
set -u
A=$1
GPU=$2
[[ "$GPU" =~ ^[0-9]$ && "$A" =~ ^m([0-9]|1[0-5])[a-z]*$ && "$3" =~ ^([0-9]|1[0-5])$ ]] || exit 7

[[ ! -e "$A" && ! -e "$A.status" ]] || exit 34
mkdir -p "$A-tmp" "$A-cache" "$A-home"
export CONDA_PREFIX=/opt/sam3d
export SAM4D_MODEL_ROOT=/opt/backend/data/models
trap 'echo $? > "$A.status"' EXIT
exec 8</tmp/cog4d-multi-object-gpu${GPU}.lock
flock -n 8 || exit 42
nvidia-smi -i "$GPU" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |tee "$A.cards" | awk -F, '$2+0>300 || $3+0>5 {exit 1} END {if (NR!=1) exit 2}'
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy LD_LIBRARY_PATH
export HOME=$V/$A-home XDG_CACHE_HOME=$V/$A-cache TMPDIR=$V/$A-tmp TEMP=$V/$A-tmp TMP=$V/$A-tmp SAM4D_TMPDIR=$V/$A-tmp SAM4D_OUTPUT_ROOT=$V/$A
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU SAM4D_SAM3_CUDA_DEVICES=0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 HF_HUB_OFFLINE=1
export NUMPY_MADVISE_HUGEPAGE=0
export SAM4D_REPO_ROOT=$R/SAM4D SAM4D_SAM3D_CONFIG=/opt/cog4d/sam3d_config_no_moge.yaml SAM4D_MAST3R_REPO=$R/mast3r
export PYTHONPATH=$R/../goal19_20261215/package/recovery/installed:$R/SAM4D:$R/SAM4D/Pi3:$R/SAM4D/sam3:$R/SAM4D/sam-3d-objects
export COG4D_SAM4D_SOURCE_ROOT=$R/SAM4D COG4D_PI3X_SOURCE_ROOT=$R/SAM4D COG4D_SAM3_SOURCE_ROOT=$R/SAM4D COG4D_SAM3D_SOURCE_ROOT=$R/SAM4D COG4D_MAST3R_SOURCE_ROOT=$R/mast3r
export COG4D_PI3_CHECKPOINT=$SAM4D_MODEL_ROOT/pi3/model.safetensors
export COG4D_PI3X_CHECKPOINT=$SAM4D_PI3X_CKPT COG4D_SAM3_CHECKPOINT=$SAM4D_SAM3_CKPT COG4D_MAST3R_CHECKPOINT=$SAM4D_MAST3R_CKPT COG4D_SAM3D_CONFIG=$SAM4D_SAM3D_CONFIG
export COG4D_PI3X_PYTHON=$SAM4D_MAIN_PYTHON COG4D_SAM3_PYTHON=$SAM4D_SAM3_PYTHON COG4D_SAM3D_PYTHON=$SAM4D_SAM3D_PYTHON COG4D_MAST3R_PYTHON=$SAM4D_MAIN_PYTHON
export COG4D_PI3X_CUDA_VISIBLE_DEVICES=$GPU COG4D_SAM3_CUDA_VISIBLE_DEVICES=$GPU COG4D_SAM3D_CUDA_VISIBLE_DEVICES=$GPU COG4D_MAST3R_CUDA_VISIBLE_DEVICES=$GPU
export COG4D_WORK_ROOT=$V/$A-workers COG4D_OUTPUT_ROOT=$V/$A
for p in "$SAM4D_MAIN_PYTHON" "$SAM4D_SAM3D_PYTHON" "$SAM4D_SAM3_PYTHON" "$SAM4D_PI3X_CKPT" "$SAM4D_SAM3_CKPT" "$SAM4D_MAST3R_CKPT" "$SAM4D_SAM3D_CONFIG"; do test -e "$p" || { echo "missing $p";exit 2; };done
date -u
mkdir "$A"
"$SAM4D_MAIN_PYTHON" -B match.py "$A" "$3"
date -u
