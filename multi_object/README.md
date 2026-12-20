# Multi-Object reconstruction

To reconstruct the seven sequences, follow the [setup and run guide](../docs/multi-object.md).
The [launcher](../scripts/run_multi_object.sh) prepares an isolated workspace,
builds the renderer and starts the workers on GPUs 0–7. It sets up the paths
and imports the workers need. You don't need a separate SAM4D checkout or a
system-wide installation under `/opt`.

## How the pipeline works

The input is camera 1 RGB, with a prompt and a reference-frame policy for each
track. Pi3X and SAM 3 provide scene geometry and object tracks. SAM 3D
completes the objects. The later stages use π³, MoGe and MASt3R to fit a
shared scale and a sequence of poses for each object.

| Step | Implementation |
| --- | --- |
| RGB inputs, prompts and reference frames | [Frame hashes](frames.json), [prompts](workers/round3/source_map), [view selection](workers/round3/src/cog4d/decomposition/reference_selection.py) |
| Rendered views and correspondence lifting | [Correspondence code](workers/round3/src/cog4d/correspondence) |
| Shared-scale trajectory estimation | [Optimizer](workers/round3/src/cog4d/grounding/optimizer.py) |
| Candidate routes and track recovery | [Candidate table](workers/goal50_20261216/lineage/edges.json), [full worker sources](https://github.com/yanglei18/COG4D/tree/89d51a7b16ac929b5d3ce5004391e9da972e476f/multi_object/goal50_20261216) |
| Execution order and GPU scheduling | [Launcher](../src/cog4d/runtime/g49.py), [scheduler](../src/cog4d/runtime/g49_schedule.py) |
| Scoring saved predictions | [Evaluator](../benchmark/evaluate.py), [OA and SG computation](workers/goal50_20261216/evaluation/score.py) |

The launcher extracts the [complete worker snapshot](../docs/multi-object.md#frozen-code-and-worker-compatibility)
into each new run directory. The smaller [workers](workers) tree contains the
key source files for reading and the files needed to score saved predictions.
See the [developer guide](../docs/development.md) to inspect generated scripts,
test a launcher change or trace an interrupted trial.

The [two repeat runs](../benchmark/README.md) use the same prompts, reference
frame choices and candidate routes. Both start from RGB with seed 0 and use
seeds 0 and 42 for additional completion proposals. They share no predicted
meshes or poses.

## Verify the source without models

From the repository root with Python 3.11 or later and Bash, run

```sh
python3 multi_object/check.py
```

This checks the source files, input manifests and generated solver scripts.
To inspect all stages offline, run `python3 multi_object/check.py --extract outputs/source`
with a new destination. Start with `outputs/source/multi_object/predict.sh`.
To check your RGB files and renderer as well, run the [preflight](../docs/multi-object.md#run).
