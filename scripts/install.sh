#!/usr/bin/env bash
# Install the Multi-Object pipeline into an activated cog4d Conda environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/install.sh [--check-only]

First run conda create -n cog4d python=3.11 pip and conda activate cog4d.
The installer prepares the CLI, isolated GPU dependencies and model sources.
--check-only verifies the current installation without installing anything.
Use WORK (default ~/cog4d-run), BACKENDS or WEIGHTS to choose storage paths.
EOF
}

fail() { printf 'COG4D setup: %s\n' "$*" >&2; exit 1; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    ""|--check-only) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

[[ ${CONDA_PREFIX:-} == /*/cog4d && -d $CONDA_PREFIX/conda-meta ]] ||
    fail "Activate the cog4d environment with conda activate cog4d first."
driver=$CONDA_PREFIX/bin/python
uv=$CONDA_PREFIX/bin/uv
root=$CONDA_PREFIX/.cog4d
main=$root/main
sam=$root/sam3d
work=${WORK:-$HOME/cog4d-run}
sources=${BACKENDS:-$work/backends}
weights=${WEIGHTS:-$work/weights}
[[ $sources == /* && $weights == /* ]] || fail "Use absolute paths for WORK, BACKENDS and WEIGHTS."
cd "$(dirname "$0")/.."
cfg=configs/multi-object
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1

"$driver" -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' ||
    fail "Use Python 3.11 in the cog4d environment."
[[ $(uname -sm) == 'Linux x86_64' ]] || fail "Multi-Object requires Linux x86-64 with NVIDIA GPUs."
for tool in git curl flock nvidia-smi; do
    command -v "$tool" >/dev/null || fail "Install $tool on the host."
done
# The prediction sandbox starts with a restricted system PATH.
for tool in bwrap g++ flock sha256sum nvidia-smi; do
    PATH=/usr/bin:/bin command -v "$tool" >/dev/null || fail "Install $tool in the system PATH."
done
bwrap --ro-bind / / --proc /proc --dev /dev /bin/true ||
    fail "Enable unprivileged user namespaces for bubblewrap on this host."

check_install() {
    "$CONDA_PREFIX/bin/cog4d" reconstruct --help >/dev/null
    "$driver" -c 'import huggingface_hub'
    "$driver" scripts/verify_release.py
    "$driver" scripts/setup_backends.py --backends "$sources" --weights "$weights" --check-only
    for prefix in "$main" "$sam"; do
        [[ $(readlink -f "$prefix/bin/python") == "$prefix/"* ]] ||
            fail "The worker interpreter must be inside $prefix."
    done
    "$main/bin/python" -I -c '
import sys, torch, torchvision, cv2, scipy, utils3d, roma, numpy
assert torch.__version__ == "2.6.0+cu124" and numpy.__version__ == "1.24.4"
assert torch.ones(1, device="cuda").item() == 1
print("Geometry and matching:", torch.__version__, sys.prefix)'
    "$sam/bin/python" -I -c '
import sys, torch, cv2, open3d, decord, spconv.pytorch, xformers, numpy
from pytorch3d import _C
import gsplat, moge, utils3d
assert torch.__version__ == "2.5.1+cu121" and numpy.__version__ == "1.26.4"
assert torch.ones(1, device="cuda").item() == 1
if any(s in torch.cuda.get_device_name(0) for s in ("A100", "H100", "H200")):
    import flash_attn
print("Segmentation and completion:", torch.__version__, sys.prefix)'
}

if [[ ${1:-} == --check-only ]]; then
    [[ -f $root/ready ]] || fail "Installation incomplete. Run bash scripts/install.sh."
    check_install
    exit 0
fi

if [[ -z ${CUDA_HOME:-} ]]; then
    if command -v nvcc >/dev/null; then
        CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
    else
        CUDA_HOME=/usr/local/cuda
    fi
fi
[[ -x $CUDA_HOME/bin/nvcc ]] || fail "Set CUDA_HOME to a CUDA 12.x toolkit containing bin/nvcc."
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12\.' || fail "Use a CUDA 12.x toolkit."
export CUDA_HOME FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-6}
export PATH="$CUDA_HOME/bin:$PATH"
if [[ -L $root || ( -e $root && ! -f $root/managed ) ]]; then
    fail "Existing unmanaged directory at $root. Use a fresh cog4d environment."
fi
mkdir -p "$root"
exec 9>"$root/install.lock"
flock -n 9 || fail "Setup is already running for this environment."
touch "$root/managed"
rm -f "$root/ready"

echo "Installing the COG4D command and model downloader"
"$driver" -m pip install --disable-pip-version-check 'uv==0.11.33'
"$uv" pip install --python "$driver" -c "$cfg/installed/driver.txt" 'huggingface_hub>=1.0,<2' .
"$driver" scripts/setup_backends.py --backends "$sources" --weights "$weights"

# Each worker needs its own stdlib inside the sandbox, even after resolving
# bin/python. A symlink to the Conda interpreter would escape its mount.
"$uv" python install --no-bin 3.11.15
python_path=$("$uv" python find --system --managed-python 3.11.15)
runtime=$(dirname "$(dirname "$(readlink -f "$python_path")")")
for prefix in "$main" "$sam"; do
    [[ ! -L $prefix ]] || fail "Unexpected symlink at $prefix."
    mkdir -p "$prefix/runtime"
    cp -a "$runtime/." "$prefix/runtime/"
    "$prefix/runtime/bin/python" -m venv --copies --without-pip "$prefix"
done

install_worker() {
    local worker=$1 index=$2
    shift 2
    "$uv" pip install --python "$root/$worker/bin/python" \
        --index "https://download.pytorch.org/whl/$index" --index-strategy unsafe-first-match \
        -c "$cfg/installed/$worker.txt" -r "$cfg/$worker.txt" pip wheel "$@"
}

echo "Installing geometry and matching dependencies"
install_worker main cu124
echo "Installing segmentation and completion dependencies"
install_worker sam3d cu121 torchaudio==2.5.1+cu121
"$uv" pip install --python "$sam/bin/python" --no-deps \
    'git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b'

echo "Building the CUDA extensions"
gpu=$("$sam/bin/python" -I -c 'import torch; print(torch.cuda.get_device_name(0))')
if [[ -z ${TORCH_CUDA_ARCH_LIST:-} ]]; then
    TORCH_CUDA_ARCH_LIST=$("$sam/bin/python" -I -c '
import torch
caps = {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
print(";".join(f"{major}.{minor}" for major, minor in sorted(caps)))')
fi
export TORCH_CUDA_ARCH_LIST
echo "CUDA architectures: $TORCH_CUDA_ARCH_LIST"
extensions=(-r "$cfg/extensions.txt")
case "$gpu" in
    *A100*|*H100*|*H200*) extensions+=(flash-attn==2.8.3) ;;
esac
PATH="$sam/bin:$PATH" UV_CONCURRENT_BUILDS=1 "$uv" pip install \
    --python "$sam/bin/python" --no-build-isolation -c "$cfg/installed/sam3d.txt" "${extensions[@]}"

check_install
touch "$root/ready"
echo "Environment ready. Download the weights with python scripts/download_models.py, then set SENSOR as in docs/data.md."
