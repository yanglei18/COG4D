# Reconstruct and evaluate Multi-Object

The [Multi-Object launcher](../scripts/run_multi_object.sh) reconstructs the
seven sequences from camera 1 RGB. It includes the prompts, reference-frame
choices and completion seeds for each track. The paper uses π³ pointmaps.
This release combines Pi3X, π³ and MoGe. See the [pipeline guide](../multi_object/README.md)
for the code behind each step.

## Prepare the inputs

Complete the [one-time installation](environment.md), download the
[model weights](models.md) and extract [Multi-Object](data.md#download-multi-object).
From the repository root, activate `cog4d` and set the path to the seven sequences.

```bash
conda activate cog4d
export SENSOR=/path/to/multi_cam_dataset
```

The directory should contain `ball/unpacked/unpack_cam_1_sync/color/00000.png`.
Allow about **160 GiB of working space per run** in addition to the models and
dataset. Use a filesystem that supports hard links. The launcher releases
scratch files as trials finish, so final output size is smaller than peak
disk usage. You can replace the output paths below with absolute paths on another
disk. If you chose [custom storage](environment.md#storage), set those paths
again when opening a new shell.

## Run

Start with the preflight. For reconstruction, choose `predict` or `evaluate`.
Each of these commands creates a new output directory.

```bash
bash scripts/run_multi_object.sh check outputs/preflight

# Reconstruct the seven sequences from RGB
bash scripts/run_multi_object.sh predict outputs/predictions

# Or reconstruct and score in a single run
python scripts/download_reference.py
bash scripts/run_multi_object.sh evaluate outputs/scored
```

The preflight builds the renderer and checks the model files, sources and
all 991 input images. CUDA inference starts with `predict` or `evaluate`.
The latter checks the evaluation data before reconstruction and scores the
predictions afterwards. If you already ran `predict`, you can
[score the saved predictions](data.md#score-saved-predictions) directly.

### Resume an interrupted run

After the previous process has stopped, repeat your original `predict` or
`evaluate` command with `--resume`. For the example above, run

```bash
bash scripts/run_multi_object.sh evaluate outputs/scored --resume
```

Use the same release, input paths, environment, GPU order, batch size, trial
range and `--keep-intermediates` setting. The launcher checks the run manifest, worker and backend sources,
renderer, model hashes and RGB inputs before reusing results. A new run still
requires an empty destination path that does not yet exist.

| Where the run stopped | What resumes |
| --- | --- |
| RGB processing or an intermediate stage | Reuse sequences with verified foundation manifests. Run the remaining sequences and rebuild later stages. |
| Final matching, before trajectory assembly | Recheck existing matches and fits with the original solver. Retry unfinished matching slots. |
| Scoring | Check completed prediction manifests and meshes. Repeat incomplete scoring and validate existing scores before including them in the summary. |

Keep the private `.work/` directory intact while a run is unfinished. The
launcher verifies and publishes each trial before releasing its scratch files.
If scoring stops, `--resume` can score the published predictions without
running the models again. After a successful run, the launcher removes
`.work/`, including partial attempts saved there during recovery. For a
finished `predict` run, use [the separate scoring command](#evaluation).

To inspect intermediate point maps, masks and matching candidates, start a
debug run with `bash scripts/run_multi_object.sh predict outputs/debug --keep-intermediates`.
This keeps the original worker layout, including `round3/` under each trial
and `.interrupted/` under the run directory if a recovery was needed.

### Runtime

We ran all seven sequences from camera 1 RGB on eight RTX 3090s with seed 0
and a MASt3R batch size of 1. The [measured version](https://github.com/yanglei18/COG4D/tree/9702cf2ddc05f36ff4b9bbe5662936a4aa6bbfc8)
used the default output settings.

| Measurement | Result |
| --- | ---: |
| Reconstruction, 991 RGB frames | 2 h 01 min 52 s |
| Full run including checks and scoring | 2 h 14 min 13 s |
| Largest sampled output directory during the run | 125.4 GiB |
| Output directory after scoring and cleanup | 8.7 GiB |

Reconstruction time runs from the first RGB job to the final prediction.
The [run record](../results/multi-object/compact/run.json) gives 7.38 seconds
per frame averaged over the full dataset. The [earlier eight-GPU run](../results/multi-object/8-gpu/run.json)
took 1 h 59 min 29 s. The compact run took 2.0% longer and kept the files
needed to inspect and rescore the predictions.

The launcher uses GPUs 0–7 by default. To select other devices, pass
distinct single-digit GPU IDs in pairs. For example, to use four GPUs, run

```bash
bash scripts/run_multi_object.sh predict outputs/four-gpu --gpus 0,1,2,3
```

Reserve the selected devices for the entire run. The scheduler assigns a
GPU pair to each active sequence, then shares completion and matching jobs
among individual GPUs. It budgets 48 GiB of host RAM per front-end pair and
20 GiB per SAM 3D worker. With less than 160 GiB available, it runs the two
initial full-resolution matching groups in sequence.

### Accelerated matching

Each MASt3R worker loads its weights once and takes the next six image pairs
when free. The launcher restores the original pair order before lifting
matches into 3D. Keep `--mast3r-batch-size 1` for reproduction. Larger
batches (2–32) process equal-sized pairs together and can change the matches.
Stage logs include the device assignments and request counts under
`resident_mast3r`. The file `diagnostics/correspondence_timings.json` records
matching and validation times.

For independent repeats, add `--trials 3` to the reconstruction command.
The launcher runs each trial from RGB in turn. Use `--first-trial 2` or
`--first-trial 3` to start at a later trial number in a fresh output directory.
The available trial labels are `r1`, `r2` and `r3`.

## Read the results

For a default run, open `multi_object/*/r1/sequences/<sequence>/` inside the
output directory. Each entry in `trajectories.json` gives the mesh path
relative to that folder and the poses indexed by frame. `camera.json` stores
camera-to-world transforms, frame IDs, timestamps and image resolutions.
`background.ply` contains the observed environment with RGB colors.
Mesh files share storage with the evaluator inputs. Copy a mesh before editing it.

| File | Contents |
| --- | --- |
| `manifest.json` | Input paths, seed, devices, model hashes and renderer version |
| `completed.json` | Completion receipt for a default run |
| `multi_object/*/r1/outputs.json` | Sequence index and checksums for the default export |
| `multi_object/*/r1/fixed_R.json` | Mesh paths and per-frame poses for the first trial |
| `multi_object/*/r1/evaluation/scores.json` | Scores for each object and frame after evaluation |
| `summary.json` | Sequence scores, failure counts and averages from `evaluate`, with sample standard deviations for multiple trials |

To locate the meshes and poses for every completed trial, run

```bash
find outputs/predictions/multi_object -name fixed_R.json
```

During prediction, look in `.work/multi_object/*/r1/steps/` for stage logs.
Completed trials keep `predictions.log` and `steps/*.log`. When a mesh
refinement fails the held-out improvement test, the parallel driver checks
both input hashes, retains the original mesh and records the decision in
`steps/bridge.log`. Missing or corrupt inputs stop the run.

### Evaluation

Use this table to compare your run on the [release evaluation data](data.md#evaluation-data).
The [eight-GPU run above](../results/multi-object/compact/summary.json) scored all
1,939 object-frame observations across 15 tracks, with no failures.
The paper used different reference surfaces.

| Sequence | Object-frames | Full OA @ 1 cm | Diagnostic OA @ 1 cm | SG @ 3 cm |
| --- | ---: | ---: | ---: | ---: |
| ball | 151 | 0.85734 | 0.89219 | 0.96924 |
| box_spin | 151 | 0.91813 | 0.96215 | 0.95786 |
| multi_obj | 359 | 0.79567 | 0.90759 | 0.88218 |
| multi_obj_ball | 360 | 0.85092 | 0.89215 | 0.95304 |
| pan | 302 | 0.67206 | 0.79642 | 0.74620 |
| pyriamid_spin | 300 | 0.80315 | 0.87903 | 0.94910 |
| spin | 316 | 0.85604 | 0.95957 | 0.87555 |
| **Macro-average** | **1,939** | **0.82190** | **0.89844** | **0.90474** |

All three columns report F-scores. Full OA measures the entire reference surface.
Diagnostic OA uses a stronger alignment and filters by visibility. SG evaluates
the objects in the scene. See the [earlier eight-GPU results](../results/multi-object/8-gpu/summary.json)
and [clean installation results](../results/multi-object/clean-install/README.md) for comparison.

### Verify the saved measurements

```bash
python scripts/verify_release.py
```

This checks the [original package inventory](../results/multi-object/8-gpu/source.json)
with [separate pins for the updated launcher](../configs/multi-object/runtime-updates.json),
the worker archive and all 1,939 object-frame IDs. It recomputes F-scores from
[precision and recall](../results/multi-object/compact/rows.json) and checks
207 comparisons with [two earlier runs](../benchmark/README.md).
To compare the code in a local build as well, add `--wheel /path/to/cog4d.whl`.

## Frozen code and worker compatibility

The installed package unpacks the [worker snapshot](https://github.com/yanglei18/COG4D/tree/89d51a7b16ac929b5d3ce5004391e9da972e476f)
into each new output directory. It sets up the workers' imports and mount
points inside a Linux sandbox. The [environment guide](environment.md)
lists all required dependencies. The output directory can contain third-party
source code and dataset files, so share only the results you intend to publish.

<details>
<summary>Verify the worker archive from Git history</summary>

Use a checkout containing the snapshot commit. If you cloned with
`--depth 1`, fetch the snapshot first.

```bash
snapshot=89d51a7b16ac929b5d3ce5004391e9da972e476f
git cat-file -e "$snapshot^{commit}" 2>/dev/null || git fetch --depth 1 origin "$snapshot"
git archive --format=tar "$snapshot" multi_object benchmark | sha256sum
```

The expected tar digest is
`bdd060bbe0afaafa1500e88de0cdbdd62cfd3c9df2d2eb3ee3081b39055d2433`.

</details>
