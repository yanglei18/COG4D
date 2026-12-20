#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/run_multi_object.sh {check|predict|evaluate} NEW_OUTPUT_DIR'
    echo 'Set SENSOR, MAIN, SAM3D, BACKENDS and WEIGHTS. For evaluate, also set REFERENCE_A.'
    echo 'evaluate starts a fresh RGB run and then scores it.'
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# != 2 ]]; then usage >&2; exit 2; fi
case "$1" in
    check) extra=(--check-only) ;;
    predict) extra=() ;;
    evaluate) extra=(--resources "${REFERENCE_A:?Set REFERENCE_A as described in docs/data.md}") ;;
    *) usage >&2; exit 2 ;;
esac
if [[ -e "$2" || -L "$2" ]]; then
    echo "Use a new output directory: $2" >&2
    exit 2
fi
: "${SENSOR:?Set SENSOR}" "${MAIN:?Set MAIN}" "${SAM3D:?Set SAM3D}"
: "${BACKENDS:?Set BACKENDS}" "${WEIGHTS:?Set WEIGHTS}"
here=$(cd "$(dirname "$0")" && pwd)
if [[ $1 == evaluate ]]; then
    if [[ -f "$REFERENCE_A/reference-a.json" ]]; then
        python "$here/download_reference.py" --resources "$REFERENCE_A" --check-only
    fi
    python "$here/check_reference.py" --resources "$REFERENCE_A" --sensor "$SENSOR"
fi
python "$here/setup_backends.py" --backends "$BACKENDS" --weights "$WEIGHTS" --check-only
python "$here/download_models.py" --weights "$WEIGHTS" --check-only
exec cog4d reconstruct "$SENSOR" "$2" --profile g49-a \
    --backends "$BACKENDS" --weights "$WEIGHTS" \
    --main-env "$MAIN" --sam3d-env "$SAM3D" \
    --gpus 0,1,2,3,4,5,6,7 --mast3r-batch-size 1 "${extra[@]}"
