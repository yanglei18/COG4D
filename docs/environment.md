# G49-A environment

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
python -m pip install .
cog4d reconstruct --help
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
g++, bubblewrap, the NVIDIA driver and Conda. Provide CUDA 12.1 development
tools for the SAM 3D extension builds. OpenCV needs the host OpenGL and GLib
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
verifies the [recorded file hashes](../configs/g49-a/backends.json).
Existing directories are checked in place. Use fresh locations if a local
checkout has diverged. Keep the trees free of extra checkpoints, local
scripts and credentials, as workers snapshot the backend sources.

## 3. Install both workers

These are inference requirements for Linux, with the principal versions
from the measured run. They do not capture every transitive package or
system library on the original host. Build each environment in a fresh
prefix. Use the worker's absolute Python path throughout.

```bash
conda create -y -p "$MAIN" python=3.11 pip
conda create -y -p "$SAM3D" python=3.11 pip
"$MAIN/bin/python" -m pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124
"$MAIN/bin/python" -m pip install -r configs/g49-a/main.txt

"$SAM3D/bin/python" -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121
"$SAM3D/bin/python" -m pip install wheel
"$SAM3D/bin/python" -m pip install -r configs/g49-a/sam3d.txt
"$SAM3D/bin/python" -m pip install --no-deps \
    'git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b'
```

The SAM 3D pointmap helpers import MoGe geometry utilities. Its prefix uses
the utility version above with its own utils3d pin. The main depth worker
loads the patched MoGe checkout separately. The prediction driver stages
SAM sources directly, so leave the two upstream model projects out of the
driver environment.

Compile CUDA extensions on a GPU build host using the matching toolkit.
Adjust `CUDA_HOME` to the local CUDA 12.1 installation. The example limits
parallel compilation to four jobs. See the [upstream SAM 3D setup](https://github.com/facebookresearch/sam-3d-objects/blob/afdf6a31522d038c44c68a0bb57aa68827380797/doc/setup.md)
for platform-specific requirements. The frozen path supplies pointmaps and
uses a compatibility stub for optional Kaolin visualization imports.

```bash
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
MAX_JOBS=4 "$SAM3D/bin/python" -m pip install --no-build-isolation -r configs/g49-a/extensions.txt
"$MAIN/bin/python" -m pip check
"$SAM3D/bin/python" -m pip check
"$MAIN/bin/python" -c 'import torch, torchvision, cv2, scipy, utils3d, roma; print(torch.__version__, torch.cuda.device_count())'
"$SAM3D/bin/python" -c 'import torch, cv2, open3d, spconv.pytorch, pytorch3d, flash_attn, gsplat, xformers; print(torch.__version__, torch.cuda.device_count())'
```

Use the [model guide](models.md) and [dataset guide](data.md) next.
Then run the [G49-A preflight](g49-a.md#run). If `bwrap` reports that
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
