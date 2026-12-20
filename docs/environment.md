# Install COG4D on Linux

Use one Conda environment for installation, reconstruction and scoring. The
[installer](../scripts/install.sh) sets up the model dependencies and checks
both CUDA runtimes. You can start the installation while waiting for
[model access](models.md#access-and-setup).

## Host requirements

Use Linux x86-64 with NVIDIA GPUs, a compatible NVIDIA driver and a CUDA 12.x
toolkit including `nvcc`. The eight-GPU run used RTX 3090s, driver 550.54.14
and CUDA toolkit 12.4. The Multi-Object launcher schedules devices in pairs.

Install Conda, Git, Bash, curl, unzip, GNU coreutils, util-linux, g++ and
bubblewrap. The sandbox uses system executables in `/usr/bin` and `/bin`.
OpenCV also needs the host OpenGL and GLib libraries. Check that the host
allows unprivileged user namespaces.

```bash
nvidia-smi -L
bwrap --ro-bind / / --proc /proc --dev /dev /bin/true
```

## Storage

The default working directory is `~/cog4d-run`. To use another disk, set
`WORK` before installation and keep the same value for future sessions.

```bash
# Optional
export WORK=/absolute/path/to/cog4d-run
```

| Location | Contents |
| --- | --- |
| `$CONDA_PREFIX/.cog4d` | Private Python runtimes and GPU libraries managed by the installer |
| `$WORK/backends` | Model source trees |
| `$WORK/weights` | Model weights and DINOv2 source |
| `$WORK/multi-object-eval` | Optional evaluation data |
| `SENSOR` | Path you supply to the [original dataset](data.md#download-multi-object) |

Allow about 31 GB for model weights, 27 GB for the Hugging Face cache and
160 GiB of temporary working space for reconstruction. Place outputs on
a filesystem that supports hard links. Conda, the GPU libraries, compilation and package
caches need additional space. Changing `WORK` leaves the Conda environment
and caches in their own locations.

## Install

Run from the repository root in Bash.

```bash
conda create -n cog4d python=3.11 pip -y
conda activate cog4d
bash scripts/install.sh
```

The installer looks for `nvcc` on `PATH` or in `/usr/local/cuda/bin`. If
your toolkit is elsewhere, set `CUDA_HOME` before running the installer.
It detects the visible GPU architectures and builds PyTorch3D and gsplat.
On A100, H100 or H200 it also installs FlashAttention for SAM 3D.
Use `MAX_JOBS` to limit build parallelism or `TORCH_CUDA_ARCH_LIST` to
specify a target architecture.

Next, [download the weights](models.md) and [prepare the dataset](data.md).
For a new session, run `conda activate cog4d`, set `SENSOR` and follow the
[run guide](multi-object.md#run). The launcher selects the correct Python
interpreter for each stage.

## Verify or resume setup

To check the installed CLI, source revisions and GPU imports without
downloading models, run

```bash
bash scripts/install.sh --check-only
```

If installation was interrupted, run `bash scripts/install.sh` again.
It reuses cached packages and checks the existing model sources. If you
edited a model checkout, choose a fresh `BACKENDS` directory to keep your
edits. Once the weights and RGB frames are available, run the
[Multi-Object preflight](multi-object.md#run).

## How dependency isolation works

The Conda environment runs the CLI, downloads and verification. Two
private Python 3.11 runtimes keep incompatible PyTorch, NumPy and utils3d
versions separate. The installer gives each runtime its own standard
library so it also works inside the prediction sandbox.

| Stage | PyTorch / CUDA | NumPy / SciPy |
| --- | --- | --- |
| Pi3, Pi3X, MoGe and MASt3R | 2.6.0 / 12.4 | 1.24.4 / 1.10.1 |
| SAM 3, SAM 3D and evaluation | 2.5.1 / 12.1 | 1.26.4 / 1.16.3 |

The [configuration guide](../configs/README.md) lists package versions and
model revisions. The [source setup script](../scripts/setup_backends.py)
fetches the model repositories, initializes MASt3R submodules and applies
the [compatibility patches](../LICENSES.md) to new checkouts.

For existing installations, `BACKENDS`, `WEIGHTS` and `EVAL_DATA` override
their respective storage paths. If you already have two working Python
prefixes, you can still set `MAIN` and `SAM3D` and run the launcher from
your existing driver environment. For a managed installation leave both unset.

## CPU tests

```bash
python -m pip install '.[dev]'
python -m pytest -q tests
python -m unittest discover -s benchmark
python multi_object/check.py
python scripts/verify_release.py
```

The [CPU workflow](../.github/workflows/cpu.yml) runs on pushes and pull
requests. It also builds the wheel, installs the CLI and compares the packaged
files with the release manifest. These tests use synthetic inputs and saved
scores. They require no model weights or Multi-Object download.
