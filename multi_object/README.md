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
| RGB preparation, prompts and completion | [Input driver](workers/goal50_20261216/raw/start.sh), [prompts](workers/round3/source_map), [frontend](workers/round3/src/cog4d) |
| Rendered views and correspondence lifting | [Correspondence code](workers/round3/src/cog4d/correspondence) |
| Shared-scale trajectory estimation | [Optimizer](workers/round3/src/cog4d/grounding/optimizer.py) |
| Fixed reference frames, candidate routes and track recovery | [Anchors](workers/goal50_20261216/raw/anchors.py), [candidate table](workers/goal50_20261216/lineage/edges.json), [downstream stages](workers/goal50_20261216/lineage/downstream.py) |
| Full execution order | [Trial launcher](workers/predict.sh), [geometry, matching and fitting](workers/goal50_20261216/run_after.sh) |

The [worker sources](workers) match the snapshot bundled with COG4D. Each
stage uses specific modules and wheels, so the directory names stay fixed.
The [launcher](../scripts/run_multi_object.sh) loads the bundled copy. Follow
the [environment guide](../docs/environment.md) to install the dependencies.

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
To check your RGB files and renderer as well, run the [preflight](../docs/multi-object.md#run).
