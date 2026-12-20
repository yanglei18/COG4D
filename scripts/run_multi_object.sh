#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/run_multi_object.sh {check|predict|evaluate} OUTPUT_DIR [options]'
    echo '       Add --resume to the same predict or evaluate command after interruption.'
    echo '       Add --keep-intermediates to predict or evaluate for a full debugging run.'
    echo '       bash scripts/run_multi_object.sh score PREDICTION_DIR [--trial 1] [--check-only]'
    echo '  check     Verify the setup, build the renderer and check all 991 RGB frames.'
    echo '  predict   Reconstruct the seven sequences from camera 1 RGB.'
    echo '  evaluate  Reconstruct from RGB and score the new predictions.'
    echo '  score     Score a saved prediction without running the models again.'
    echo 'Activate cog4d, run bash scripts/install.sh once, and export SENSOR.'
    echo 'WORK defaults to $HOME/cog4d-run. Override BACKENDS ($WORK/backends),'
    echo 'WEIGHTS ($WORK/weights) or EVAL_DATA ($WORK/multi-object-eval) as needed.'
    echo 'Options: --gpus 0,1,2,3,4,5,6,7  --trials 1  --first-trial 1  --mast3r-batch-size 1'
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
mode=$1
output=$2
shift 2
gpus=0,1,2,3,4,5,6,7
batch=1
options=()
trial=1
resume=0
while (( $# )); do
    if [[ $mode == score ]]; then
        case "$1" in
            --check-only) options+=(--check-only) ;;
            --trial)
                [[ ${2:-} =~ ^[123]$ ]] || { usage >&2; exit 2; }
                trial=$2
                shift ;;
            *) usage >&2; exit 2 ;;
        esac
        shift
        continue
    fi
    if [[ ( $1 == --resume || $1 == --keep-intermediates ) && ( $mode == predict || $mode == evaluate ) ]]; then
        if [[ $1 == --resume ]]; then resume=1; fi
        options+=("$1")
        shift
        continue
    fi
    if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
    case "$1" in
        --gpus) gpus=$2 ;;
        --mast3r-batch-size) batch=$2 ;;
        --trials|--first-trial) options+=("$1" "$2") ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done
case "$mode" in
    check) options+=(--check-only) ;;
    predict|evaluate|score) ;;
    *) usage >&2; exit 2 ;;
esac
if (( resume )); then
    if [[ ! -f "$output/manifest.json" || -L "$output" ]]; then
        echo "Resume requires an existing run with manifest.json: $output" >&2
        exit 2
    fi
elif [[ $mode != score && ( -e "$output" || -L "$output" ) ]]; then
    echo "Use a new output directory: $output" >&2
    exit 2
fi
: "${SENSOR:?Set SENSOR}"
WORK=${WORK:-$HOME/cog4d-run}
BACKENDS=${BACKENDS:-$WORK/backends}
WEIGHTS=${WEIGHTS:-$WORK/weights}
python_cmd=python
cog4d_cmd=cog4d
if [[ -z ${SAM3D:-} || ( $mode != score && -z ${MAIN:-} ) ]]; then
    : "${CONDA_PREFIX:?Run conda activate cog4d and bash scripts/install.sh first}"
    unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
    export PYTHONNOUSERSITE=1
    runtime=$CONDA_PREFIX/.cog4d
    MAIN=${MAIN:-$runtime/main}
    SAM3D=${SAM3D:-$runtime/sam3d}
    python_cmd=$CONDA_PREFIX/bin/python
    cog4d_cmd=$CONDA_PREFIX/bin/cog4d
    if [[ ! -f "$runtime/ready" ]]; then
        echo "Missing $runtime/ready. Run conda activate cog4d and bash scripts/install.sh." >&2
        exit 2
    fi
    for tool in "$python_cmd" "$cog4d_cmd" "$MAIN/bin/python" "$SAM3D/bin/python"; do
        if [[ ! -f "$tool" || ! -x "$tool" ]]; then
            echo "Missing or non-executable $tool. Check overrides or run bash scripts/install.sh in cog4d." >&2
            exit 2
        fi
    done
fi
here=$(cd "$(dirname "$0")" && pwd)
if [[ $mode == evaluate || $mode == score ]]; then
    EVAL_DATA=${EVAL_DATA:-${REFERENCE_A:-$WORK/multi-object-eval}}
    if [[ ! -d "$EVAL_DATA" ]]; then
        echo "Missing evaluation directory $EVAL_DATA. Set EVAL_DATA as described in docs/data.md." >&2
        exit 2
    fi
    options+=(--resources "$EVAL_DATA")
    if [[ -f "$EVAL_DATA/multi-object-evaluation.json" || -f "$EVAL_DATA/reference-a.json" ]]; then
        "$python_cmd" "$here/download_reference.py" --resources "$EVAL_DATA" --check-only
    fi
    if [[ $mode == score ]]; then
        # Only read data from the selected run. Use code and a renderer from this checkout.
        predictions=("$output"/multi_object/*/"r$trial")
        if [[ ${#predictions[@]} != 1 || ! -f ${predictions[0]}/fixed_R.json ]]; then
            echo "Expected one completed trial r$trial in $output." >&2
            exit 2
        fi
        unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
        "$python_cmd" "$here/../multi_object/build_renderer.py"
        exec "$SAM3D/bin/python" -B "$here/../benchmark/evaluate.py" "${predictions[0]}" \
            --sensor "$SENSOR" "${options[@]}"
    fi
    "$python_cmd" "$here/check_reference.py" --resources "$EVAL_DATA" --sensor "$SENSOR"
fi
"$python_cmd" "$here/setup_backends.py" --backends "$BACKENDS" --weights "$WEIGHTS" --check-only
exec "$cog4d_cmd" reconstruct "$SENSOR" "$output" --profile g49-a \
    --backends "$BACKENDS" --weights "$WEIGHTS" \
    --weights-manifest "$here/../configs/multi-object/weights.json" \
    --main-env "$MAIN" --sam3d-env "$SAM3D" \
    --gpus "$gpus" --mast3r-batch-size "$batch" ${options[@]+"${options[@]}"}
