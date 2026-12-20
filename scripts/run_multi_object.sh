#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/run_multi_object.sh {check|predict|evaluate} NEW_OUTPUT_DIR [options]'
    echo '  check     Verify the setup, build the renderer and check all 991 RGB frames.'
    echo '  predict   Reconstruct the seven sequences from camera 1 RGB.'
    echo '  evaluate  Reconstruct from RGB and score the new predictions.'
    echo 'Set SENSOR, MAIN, SAM3D, BACKENDS and WEIGHTS. For evaluate, also set EVAL_DATA.'
    echo 'Options: --gpus 0,1,2,3,4,5,6,7  --trials 1  --first-trial 1  --mast3r-batch-size 1'
    echo 'See docs/data.md to score saved predictions.'
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
mode=$1
output=$2
shift 2
gpus=0,1,2,3,4,5,6,7
batch=1
repeats=()
while (( $# )); do
    if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
    case "$1" in
        --gpus) gpus=$2 ;;
        --mast3r-batch-size) batch=$2 ;;
        --trials|--first-trial) repeats+=("$1" "$2") ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done
case "$mode" in
    check) extra=(--check-only) ;;
    predict) extra=() ;;
    evaluate)
        # Keep existing installations working with the original variable.
        EVAL_DATA=${EVAL_DATA:-${REFERENCE_A:-}}
        extra=(--resources "${EVAL_DATA:?Set EVAL_DATA as described in docs/data.md}")
        ;;
    *) usage >&2; exit 2 ;;
esac
if [[ -e "$output" || -L "$output" ]]; then
    echo "Use a new output directory: $output" >&2
    exit 2
fi
: "${SENSOR:?Set SENSOR}" "${MAIN:?Set MAIN}" "${SAM3D:?Set SAM3D}"
: "${BACKENDS:?Set BACKENDS}" "${WEIGHTS:?Set WEIGHTS}"
here=$(cd "$(dirname "$0")" && pwd)
if [[ $mode == evaluate ]]; then
    if [[ -f "$EVAL_DATA/multi-object-evaluation.json" || -f "$EVAL_DATA/reference-a.json" ]]; then
        python "$here/download_reference.py" --resources "$EVAL_DATA" --check-only
    fi
    python "$here/check_reference.py" --resources "$EVAL_DATA" --sensor "$SENSOR"
fi
python "$here/setup_backends.py" --backends "$BACKENDS" --weights "$WEIGHTS" --check-only
python "$here/download_models.py" --weights "$WEIGHTS" --check-only
exec cog4d reconstruct "$SENSOR" "$output" --profile g49-a \
    --backends "$BACKENDS" --weights "$WEIGHTS" \
    --main-env "$MAIN" --sam3d-env "$SAM3D" \
    --gpus "$gpus" --mast3r-batch-size "$batch" "${repeats[@]}" "${extra[@]}"
