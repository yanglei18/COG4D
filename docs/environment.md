# Multi-Object environment setup

Use a Linux x86-64 machine with NVIDIA GPUs. The measured run used eight
RTX 3090s, driver 550.54.14 and Python 3.11. Choose a disk with around
160 GiB free **per trial**, plus space for the dataset, environments,
models and download cache. Read the [model access requirements](models.md)
early, as Meta reviews two separate requests.

## 1. Install the driver

Run the commands below in Bash from the repository root. Choose a writable
absolute path outside this checkout. Keep these variables in the same shell.
Use a dedicated working disk for large outputs.

```bash
export WORK="$HOME/cog4d-run"
export MAIN="$WORK/envs/main" SAM3D="$WORK/envs/sam3d"
export BACKENDS="$WORK/backends" WEIGHTS="$WORK/weights"
mkdir -p "$WORK/envs"
python3.11 -m venv "$WORK/envs/driver"
source "$WORK/envs/driver/bin/activate"
python -m pip install -c configs/multi-object/installed/driver.txt .
bash scripts/run_multi_object.sh --help
python scripts/verify_release.py
```

The CLI runs lightweight orchestration. Two independent Python prefixes
provide the CUDA runtimes. Keep them separate so each worker sees the
correct versions of PyTorch, NumPy and utils3d.

| Prefix | Tasks | Recorded Python | PyTorch / CUDA | NumPy / SciPy |
| --- | --- | --- | --- | --- |
| `MAIN` | Pi3, Pi3X, MoGe and MASt3R | 3.11.3 | 2.6.0 / 12.4 | 1.24.4 / 1.10.1 |
| `SAM3D` | SAM 3, SAM 3D Objects, geometry and evaluation | 3.11.14 | 2.5.1 / 12.1 | 1.26.4 / 1.16.3 |

## 2. Prepare the model source trees

Install Git, Bash, GNU coreutils, util-linux (`flock`), curl, unzip,
g++, bubblewrap and the NVIDIA driver. Use Conda or the self-contained
Python setup below. Provide a CUDA 12.x toolkit with nvcc for the SAM 3D
extension builds. OpenCV needs the host OpenGL and GLib
libraries. Check that the host allows unprivileged user namespaces.

```bash
nvidia-smi -L
bwrap --ro-bind / / --proc /proc --dev /dev /bin/true
python scripts/setup_backends.py --backends "$BACKENDS" --weights "$WEIGHTS"
python scripts/setup_backends.py --backends "$BACKENDS" --weights "$WEIGHTS" --check-only
```

The [setup script](../scripts/setup_backends.py) fetches specific Git revisions
for Pi3, MoGe, SAM 3, SAM 3D Objects and MASt3R with DUSt3R and CroCo.
It installs the full DINOv2 repository under `$WEIGHTS/dinov2/repo`.
It applies [the compatibility patches](../LICENSES.md) to new checkouts and
verifies the [recorded file hashes](../configs/multi-object/backends.json).
Existing directories are checked in place. Use fresh locations if a local
checkout has diverged. Keep the trees free of extra checkpoints, local
scripts and credentials, as workers snapshot the backend sources.

## 3. Install both workers

Choose **one** way to create the two prefixes. Use fresh directories.
The workers resolve the real path of `bin/python` before running a subprocess.
An ordinary virtual environment with a symlink to an external Python can lose
its imports inside the sandbox, even when a direct import works on the host.

### Option A · Self-contained Python on Linux

The clean installation used uv 0.11.33 and CPython 3.11.15. With the driver
environment active, put a complete runtime under each worker directory.
Use `--copies` so that every worker still sees its own site-packages.

```bash
python -m pip install uv==0.11.33
uv python install 3.11.15
(
    set -eu
    runtime=$(uv python find --system --managed-python 3.11.15)
    for prefix in "$MAIN" "$SAM3D"; do
        mkdir "$prefix"
        cp -a "$(dirname "$(dirname "$runtime")")" "$prefix/runtime"
        "$prefix/runtime/bin/python" -m venv --copies --without-pip "$prefix"
    done
)
```

### Option B · Conda

```bash
python -m pip install uv==0.11.33
conda create -y -p "$MAIN" python=3.11 pip
conda create -y -p "$SAM3D" python=3.11 pip
```

### Worker dependencies for both options

The [installed package lists](../configs/multi-object/installed) record the clean
Linux environment, including transitive dependencies. Use them as constraints
in the order below so PyTorch is available before the extension builds. Some
packages appear on both official indexes with different versions. The commands
allow uv to check PyPI when the PyTorch index lacks the pinned version.
Use the two named indexes without additional third-party mirrors.

```bash
uv pip install --python "$MAIN/bin/python" --index https://download.pytorch.org/whl/cu124 \
    --index-strategy unsafe-first-match -c configs/multi-object/installed/main.txt \
    -r configs/multi-object/main.txt pip wheel
uv pip install --python "$SAM3D/bin/python" --index https://download.pytorch.org/whl/cu121 \
    --index-strategy unsafe-first-match -c configs/multi-object/installed/sam3d.txt \
    -r configs/multi-object/sam3d.txt pip wheel torchaudio==2.5.1+cu121
uv pip install --python "$SAM3D/bin/python" --no-deps \
    'git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b'
```

The SAM 3D pointmap helpers import MoGe geometry utilities. Its prefix uses
the utility version above with its own utils3d pin. The main depth worker
loads the patched MoGe checkout separately. The prediction driver stages
SAM sources directly, so leave the two upstream model projects out of the
driver environment.

Compile CUDA extensions on a GPU build host. Set `CUDA_HOME` to the local
toolkit. The RTX 3090 example uses nvcc 12.4 with the cu121 wheels and targets
compute capability 8.6. Adjust the architecture for other cards.
See the [upstream SAM 3D setup](https://github.com/facebookresearch/sam-3d-objects/blob/afdf6a31522d038c44c68a0bb57aa68827380797/doc/setup.md)
for platform-specific requirements. The frozen path supplies pointmaps and
uses a compatibility stub for optional Kaolin visualization imports.

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6 FORCE_CUDA=1
nvcc --version
PATH="$SAM3D/bin:$PATH" MAX_JOBS=6 uv pip install --python "$SAM3D/bin/python" \
    --no-build-isolation -c configs/multi-object/installed/sam3d.txt -r configs/multi-object/extensions.txt
```

On A100, H100 or H200, [the pinned SAM 3D code](https://github.com/facebookresearch/sam-3d-objects/blob/afdf6a31522d038c44c68a0bb57aa68827380797/sam3d_objects/pipeline/inference_pipeline.py#L11-L21)
selects FlashAttention. Install `flash-attn==2.8.3` with `--no-build-isolation`
in `SAM3D` on those hosts. The RTX 3090 run skips it.

### Check the interpreters

```bash
"$(readlink -f "$MAIN/bin/python")" -c 'import torch, torchvision, cv2, scipy, utils3d, roma; print(torch.__version__, torch.cuda.device_count())'
"$(readlink -f "$SAM3D/bin/python")" -c 'import torch, cv2, open3d, decord, spconv.pytorch, pytorch3d, gsplat, xformers; print(torch.__version__, torch.cuda.device_count())'
```

These imports exercise the worker dependencies. Dependency checkers can flag
the platform metadata of the Linux decord 0.6.0 wheel and the missing Gradio
dependency of MoGe. The pipeline imports MoGe utilities only. It never starts
the optional Gradio app.

Use the [model guide](models.md) and [dataset guide](data.md) next.
Then run the [Multi-Object preflight](multi-object.md#run). If `bwrap` reports that
namespaces are unavailable, use a host where user namespaces are enabled.
The CLI mounts each prefix at its original absolute path and maps worker
paths inside the sandbox. No system-wide `/opt` installation is needed.

## CPU tests

```bash
python -m pip install '.[dev]'
python -m pytest -q tests
python -m unittest discover -s benchmark
python multi_object/check.py
```

These checks cover scheduling, the history-mesh fallback, MASt3R workers,
the score aggregator and the frozen driver files. They do not run GPU inference.
