# Reconstruct the seven Multi-Object sequences

Start with the [Multi-Object guide](../docs/multi-object.md) for the current release.
The two recorded runs each
started with camera 1 RGB images, object prompts and fixed selection policies.
The frontend used Pi3X, SAM 3 and SAM 3D. Later stages used Pi3 estimates,
MoGe depth, MASt3R matches and the shared-scale trajectory solver. Keep the
stage versions together when reproducing this setup.

## Where to start

| Step | Implementation |
| --- | --- |
| RGB preparation, prompts and completion | [Input driver](goal50_20261216/raw/start.sh), [prompts](round3/source_map), [frontend](round3/src/cog4d) |
| Rendered views and correspondence lifting | [Correspondence code](round3/src/cog4d/correspondence) |
| Shared-scale trajectory estimation | [Optimizer](round3/src/cog4d/grounding/optimizer.py) |
| Fixed reference frames, candidate routes and track recovery | [Anchors](goal50_20261216/raw/anchors.py), [candidate table](goal50_20261216/lineage/edges.json), [downstream stages](goal50_20261216/lineage/downstream.py) |
| Full execution order | [Trial launcher](predict.sh), [geometry, matching and fitting](goal50_20261216/run_after.sh) |

The numbered directories preserve the relative imports and exact stage
versions used by the experiment. The driver under `goal50_20261216` runs
the seven sequences. Earlier directories contain operators and their pinned pure-Python
COG4D wheels. The driver loads them by stage. Do not install them all into
one environment.

The reference-frame schedule and candidate branches are fixed per track.
G04 and G08 retain frame eligibility keys with null values. No past poses,
meshes or RGB predictions are supplied to the driver. A primary seed of 0
and auxiliary completion proposals with seeds 0 and 42 were used in both
runs. The third trial was interrupted and contributes no results.

## Verify the source without models

From the repository root with Python 3.11+ and Bash, run

```sh
python3 multi_object/check.py
```

This verifies the shipped code and input manifests, compares the policy
files with their wheel and checks the generated solver scripts. The separate
[benchmark report](../benchmark/README.md) recomputes the published means
from saved precision and recall values.

## Prepare a Linux environment for inference

Use a writable copy of this directory mounted at `/opt/cog4d` and the paths
below. Use a bind mount for the code so that its resolved path stays the same.
The original trials used two GeForce RTX 3090 GPUs, driver 550.54.14 and
Python 3.11. The release maps the two devices to GPU 0 and GPU 1. Both need
to be idle at launch. Use Linux with Git, Bash, GNU coreutils, flock, g++,
the NVIDIA driver and CUDA-compatible PyTorch builds.

| Location | Required input |
| --- | --- |
| `/opt/multi_object` | Multi-Object sensor tree with the original PNGs |
| `/opt/main/bin/python` | Frontend environment with PyTorch 2.6.0+cu124, NumPy 1.24.4 and SciPy 1.10.1 in the recorded runs |
| `/opt/sam3d/bin/python` | SAM 3, SAM 3D and geometry environment with PyTorch 2.5.1+cu121, NumPy 1.26.4, SciPy 1.16.3, OpenCV 4.9, Open3D 0.18 and trimesh 4.9 in the recorded runs |
| `/opt/cog4d/mo90/SAM4D` | Compatible SAM4D checkout with sam4d_pipeline, Pi3, MoGe, sam3 and sam-3d-objects at revision `bd53c374a9cd680249ddc4cff595c0f5ccef43b4` |
| `/opt/cog4d/mo90/mast3r` | MASt3R checkout including dust3r at revision `f5209afc300cec36239a7ac992263f36847bbba0` |
| `/opt/backend/data/models` | Checkpoints listed below |

Install the respective backends and their CUDA dependencies in the appropriate
environments. The drivers also use Pillow, hydra-core, OmegaConf and safetensors.
The versions above describe the original environment and are not a complete
dependency lock. The matching SAM4D checkout and external models must be
obtained separately. Access to them is required for fresh inference.

Supply `pi3/model.safetensors`, `pi3/model_pi3x.safetensors`, `moge2/model.pt`,
`sam3/sam3.pt`, `mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth`
and the SAM 3D component files listed in [the pipeline configuration](sam3d_config_no_moge.yaml)
under the model root. See [env.sh](env.sh) and the [checkpoint pins](round3/configs/full_real.yaml).

Use `<sequence>/unpacked/unpack_cam_1_sync/color/00000.png` and subsequent
zero-based frames under the sensor root. The expected frame counts are

| ball | box_spin | multi_obj | multi_obj_ball | pan | pyriamid_spin | spin |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 151 | 151 | 140 | 90 | 151 | 150 | 158 |

## Run one trial

Inside the prepared Linux environment, run

```sh
cd /opt/cog4d
/opt/sam3d/bin/python build_renderer.py
/opt/sam3d/bin/python check.py --inputs /opt/multi_object
bash predict.sh r1
```

The launcher verifies input hashes before inference and refuses to overwrite
a trial. It stops after writing `goal50_20261216/r1/fixed_R.json`. Keep this
manifest with the meshes and depth products in the trial directory.
[Scoring](../benchmark/README.md) uses a separate reference bundle. The
repository does not contain those reference data.

We changed the original server paths, device indices and local renderer build
for distribution. The launcher checks each RGB digest and the object queries
independently of the installation path. The statistics come from the original
runs, before these packaging changes. Cross-machine agreement has not been tested.
