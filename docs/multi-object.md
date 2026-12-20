# Reconstruct and evaluate Multi-Object

The [Multi-Object launcher](../scripts/run_multi_object.sh) reconstructs the
seven sequences from camera 1 RGB. It includes the prompts, reference-frame
choices and completion seeds for each track. The paper uses π³ pointmaps.
This release combines Pi3X, π³ and MoGe. See the [pipeline guide](../multi_object/README.md)
for the code behind each step.

## Prepare the inputs

Follow the [Linux environment guide](environment.md), download the
[model weights](models.md) and extract [Multi-Object](data.md#download-multi-object).
Use the same shell for setup and reconstruction. Allow about **160 GiB of
working space per run**, separate from the models and dataset. Choose a new
output directory on disk outside the source, environment and input trees.

Set these variables to existing absolute paths.

| Variable | Contents |
| --- | --- |
| `SENSOR` | Multi-Object root with `<scene>/unpacked/unpack_cam_1_sync/color/00000.png` and subsequent frames |
| `BACKENDS` | Independent source directories `Pi3`, `MoGe`, `sam3`, `sam-3d-objects`, and `mast3r` with its `dust3r` submodule |
| `WEIGHTS` | [Model weights and DINOv2 sources](models.md) |
| `MAIN` | Main Python environment prefix, containing `bin/python` |
| `SAM3D` | SAM 3, SAM 3D and evaluation environment prefix, containing `bin/python` |
| `EVAL_DATA` | [Multi-Object evaluation data](data.md#evaluation-data), required only for scoring |

## Run

Check the setup first, then choose either `predict` or `evaluate`. Each
command creates its own output directory.

```bash
bash scripts/run_multi_object.sh check "$WORK/preflight"

# RGB reconstruction only
bash scripts/run_multi_object.sh predict "$WORK/predictions"

# Reconstruct and score using synchronized depth and the evaluation data
export EVAL_DATA="$WORK/multi-object-eval"
python scripts/download_reference.py --resources "$EVAL_DATA"
bash scripts/run_multi_object.sh evaluate "$WORK/scored"
```

The preflight builds the renderer and checks the model files, sources and
all 991 input images. CUDA inference starts with `predict` or `evaluate`.
The latter checks the evaluation data before reconstruction and scores the
predictions afterwards. If you already ran `predict`, you can
[score the saved predictions](data.md#score-saved-predictions) directly.

### Runtime

On eight dedicated RTX 3090s, reconstruction took about two hours for 991
frames across seven sequences. See the [stage timings](../results/multi-object/8-gpu/run.json).
The launcher uses GPUs 0–7 by default. To select other devices, pass
distinct single-digit GPU IDs in pairs. For example, to use four GPUs, run

```bash
bash scripts/run_multi_object.sh predict "$WORK/four-gpu" --gpus 0,1,2,3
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

| File | Contents |
| --- | --- |
| `manifest.json` | Input paths, seed, devices, model hashes and renderer version |
| `multi_object/*/r1/fixed_R.json` | Mesh paths and per-frame poses for the first trial |
| `multi_object/*/r1/evaluation/scores.json` | Scores for each object and frame after evaluation |
| `summary.json` | Sequence scores, failure counts and averages from `evaluate`, with sample standard deviations for multiple trials |

To locate the meshes and poses for every completed trial, run

```bash
find "$WORK/predictions/multi_object" -name fixed_R.json
```

If a stage stops, check the logs in its trial directory. When a mesh
refinement fails the held-out improvement test, the parallel driver checks
both input hashes, retains the original mesh and records the decision in
`steps/bridge.log`. Missing or corrupt inputs stop the run.

### Evaluation

The [per-sequence scores](../results/multi-object/clean-install/README.md)
cover 15 tracks and 1,939 object-frame observations. Compare full-surface OA
and visibility-filtered OA separately. Both use 1 cm. SG uses 3 cm.
The [dedicated eight-GPU run](../results/multi-object/8-gpu/summary.json)
scored 0.82084, 0.89825 and 0.90232 respectively. Both runs use the
[evaluation data](data.md#evaluation-data) rebuilt for this release.
The paper used different reference surfaces.

### Verify the saved measurements

```bash
python scripts/verify_release.py
```

This checks the [package files](../results/multi-object/8-gpu/source.json),
worker archive and all 1,939 object-frame IDs. It recomputes F-scores from
[precision and recall](../results/multi-object/8-gpu/rows.json) and checks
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
