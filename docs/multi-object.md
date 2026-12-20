# Reconstruct and evaluate Multi-Object

Use `scripts/run_multi_object.sh` to reconstruct all seven sequences. The paper
uses π³ pointmaps. This release combines Pi3X, π³ and MoGe and retains the
original per-sequence policies, camera 1 PNGs, object prompts, completion
seeds and downstream stages. For a new video, use the regular
`cog4d reconstruct` command with a prompt. Its generic settings differ
from this experiment.

## Prepare the inputs

Follow the [Linux environment guide](environment.md), [model guide](models.md)
and [dataset guide](data.md). Reserve GPUs 0 through 7 for the entire run.
The driver checks GPU availability
and takes locks under `/tmp`. Other jobs may ignore these locks. A busy
primary GPU can stop a later stage even if other cards are available.
Allow about 160 GiB of free
working space for one run and more for repeats. Use a fresh output directory
outside the input, source and environment trees.

Set these variables to existing absolute paths.

| Variable | Contents |
| --- | --- |
| `SENSOR` | Multi-Object root with `<scene>/unpacked/unpack_cam_1_sync/color/00000.png` and subsequent frames |
| `BACKENDS` | Independent source directories `Pi3`, `MoGe`, `sam3`, `sam-3d-objects`, and `mast3r` with its `dust3r` submodule |
| `WEIGHTS` | Checkpoint tree described below |
| `MAIN` | Main Python environment prefix, containing `bin/python` |
| `SAM3D` | SAM 3, SAM 3D and evaluation environment prefix, containing `bin/python` |
| `EVAL_DATA` | [Multi-Object evaluation data](data.md#evaluation-data), required only for scoring |

The [source setup script](../scripts/setup_backends.py) pins the backend
trees. The [downloader](../scripts/download_models.py) prepares the
following files after model access is granted.

```text
weights/
  pi3/model.safetensors
  pi3/model_pi3x.safetensors
  sam3/sam3.pt
  mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
  moge2/model.pt
  dinov2/repo/hubconf.py
  dinov2/dinov2_vitl14_reg4_pretrain.pth
  sam3d/    # component YAML and checkpoint files for SAM 3D Objects
```

The DINOv2 repo must contain its full source tree. See the
[SAM 3D component list](https://github.com/yanglei18/COG4D/blob/89d51a7/multi_object/sam3d_config_no_moge.yaml)
for the exact filenames.

## Run

In the driver environment, run the preflight once. Then choose one of the
two reconstruction commands. Each command requires a new output directory.

```bash
bash scripts/run_multi_object.sh check "$WORK/preflight"

# RGB reconstruction only
bash scripts/run_multi_object.sh predict "$WORK/predictions"

# Reconstruct and score using synchronized depth and the evaluation data
export EVAL_DATA="$WORK/multi-object-eval"
python scripts/download_reference.py --resources "$EVAL_DATA"
bash scripts/run_multi_object.sh evaluate "$WORK/scored"
```

The preflight verifies the source and model files, compiles the renderer,
checks all 991 RGB hashes and writes a manifest. It does not test CUDA
inference. The `evaluate` wrapper also checks the evaluation data before launching
the prediction workers. It then scores their output separately.
A failed stage stops the command. Use
the stage logs under `multi_object/goal50_20261216/r*/` to diagnose it.
Existing output directories are never overwritten.

The scheduler assigns each RGB sequence a pair of devices, then distributes
independent completion and matching tasks across individual devices. It
keeps one trial active at a time and waits for all required matches before
each trajectory update. For a separate fresh run labeled r2 or r3, set
`--first-trial 2` or `--first-trial 3` in a new output directory.

The number of simultaneous jobs also depends on available **host RAM**.
The scheduler budgets 48 GiB per front-end pair and 20 GiB per SAM 3D
worker. The two initial full-resolution matching groups run sequentially
below 160 GiB available. These estimates are admission checks, not hard
memory limits. Use disk-backed working storage when possible. Output files
on tmpfs compete with inference for RAM. `manifest.json` records the GPU
list and hashes of generated launchers. Omitting `--gpus` uses the original
two-device schedule.

With `--gpus`, when a history mesh refinement fails the held-out improvement
test, the parallel driver keeps that trial's unmodified history mesh. It checks
the mesh against both input digests and records `G35 retained history mesh`
in `steps/bridge.log`. Other rejection reasons and missing or corrupt inputs
still stop the run. The acceptance threshold, alignment and evaluator are
unchanged. The original two-device driver without `--gpus` still stops on
this rejection.

### Runtime

On eight dedicated RTX 3090s, reconstruction took about two hours for
991 frames across seven sequences. See the [timing breakdown](../results/g49-a-8gpu/run.json)
for the hardware configuration and stage timings.

### Accelerated matching

The launcher selects the Multi-Object settings automatically. For custom GPU
assignments or repeated runs, use the underlying command below. The profile
name `g49-a` identifies the configuration used in the published run records.

```bash
cog4d reconstruct "$SENSOR" "$WORK/predictions" --profile g49-a \
  --backends "$BACKENDS" --weights "$WEIGHTS" \
  --main-env "$MAIN" --sam3d-env "$SAM3D" \
  --gpus 0,1,2,3,4,5,6,7 --mast3r-batch-size 1
```

Each active MASt3R worker loads the weights once per matcher lifetime.
During initial matching, free workers take the next group of six pairs.
The parent restores request order before the frozen code lifts the matches
into 3D. If the two geometry groups run concurrently, they receive disjoint
device lists. Busy or locked auxiliary devices are skipped. The retry and
object-level stages keep one worker per active job. Models are released
when that matcher closes. No predictions are shared across trials.

Use **1** to preserve the original per-pair forward pass. The scheduling
group size and the neural network batch size are independent. Values from 2
to 32 batch equal-sized image pairs and can change reciprocal matches.
Treat these as separate experiments. Omitting `--mast3r-batch-size` leaves
the original matching worker in place, even with `--gpus`.

The run manifest records the selected mode, batch size and launcher hashes.
Look for `resident_mast3r` in each stage log for the actual devices, request
count, per-device cumulative counts and worker time. Use
`diagnostics/correspondence_timings.json` for stage timings including
validation. A matching speedup only applies to that part of reconstruction.

The raw CLI accepts `--resources "$EVAL_DATA"` for scoring and
`--trials 3` for three sequential trials. Its evaluator checks resources
after prediction. Use the [evaluation data check](data.md#evaluation-data)
before launching with the raw CLI.

## Read the results

* `manifest.json` identifies the release, runtime source snapshot, seed,
  weights and compiled renderer.
* `multi_object/goal50_20261216/rN/fixed_R.json` identifies each trial's
  final meshes and frame poses. `evaluation/scores.json` contains its
  per-observation scores when evaluation is enabled.
* When scoring is enabled, `summary.json` reports each successful trial and sequence, including
  failures, means, sample standard deviations and differences from the
  historical two-run mean. One trial has no sample standard deviation.
  Check the number of completed trials before reporting a result.

### Evaluation

The [per-sequence results from a clean installation](../results/g49-a-public/README.md)
cover 15 objects and 1,939 object-frame observations across seven sequences.
Keep original OA at 1 cm separate from diagnostic OA with
stronger alignment and visibility filtering. SG uses 3 cm. The
[recorded eight-GPU run](../results/g49-a-8gpu/summary.json) scored
0.82084, 0.89825 and 0.90232 respectively. Both runs use the [evaluation data](data.md#evaluation-data)
rebuilt for this release. The paper used different reference surfaces.

### Verify the saved measurements

Run `python scripts/verify_release.py` from the checkout. It verifies
the measured package files and archive, checks all 1,939 ordered IDs,
recomputes the per-frame F-scores and checks 207 comparisons against
the two earlier runs. The [rows](../results/g49-a-8gpu/rows.json) use the
`COLUMNS` order in [report.py](../benchmark/report.py). The fresh run
uses its own `r1` directory. The two historical repeats live under
`benchmark/` and are separate experiments.

The [source record](../results/g49-a-8gpu/source.json) identifies the
experimental wheel and its 222 package files. The distribution metadata
and documentation have since changed. To compare an installed build,
run `python scripts/verify_release.py --wheel /path/to/cog4d.whl`.
This compares the complete `cog4d/` payload. The
[run record](../results/g49-a-8gpu/run.json) preserves the hardware,
configuration and timers with host paths removed. Its native Git ID
includes non-runtime files from the original machine. Public setup checks
the pinned Python files and SAM vocabulary directly and omits an unrelated
standalone demonstration script from the original SAM directory.

## Frozen code and worker compatibility

The package includes a Git archive of `multi_object` and `benchmark`
from [89d51a7](https://github.com/yanglei18/COG4D/tree/89d51a7).
To check or rebuild it from a checkout of the public repository, run

```bash
git archive --format=tar 89d51a7b16ac929b5d3ce5004391e9da972e476f multi_object benchmark | gzip -n > g49-a.tar.gz
gzip -dc g49-a.tar.gz | sha256sum
```

The expected tar digest is
`bdd060bbe0afaafa1500e88de0cdbdd62cfd3c9df2d2eb3ee3081b39055d2433`.
The archive is unpacked under the new output directory. Its versioned
workers retain their original import names and checksums. Within the
prediction namespace, `mo90/SAM4D` points to a private runtime snapshot
of the COG4D adapters, thin import aliases and four upstream source
trees. No SAM4D checkout, Python installation or environment script is
required. The snapshot's own Git ID is recorded. Do not redistribute
the output directory as a code release, since it contains third-party
sources and may contain dataset material.
