# Maintaining the seven-sequence Multi-Object pipeline

## Follow a prediction

[run_multi_object.sh](../scripts/run_multi_object.sh) calls
`cog4d reconstruct --profile g49-a`. The [CLI](../src/cog4d/cli.py) registers
[reconstruct](../src/cog4d/runtime/reconstruct.py), which dispatches this profile
to [g49.run](../src/cog4d/runtime/g49.py) before the general reconstruction path.
For scene profiles, object slots and shared paths, start with
[multi_object_spec.py](../src/cog4d/runtime/multi_object_spec.py).

1. [g49_bundle.py](../src/cog4d/runtime/g49_bundle.py) checks the tar digest
   and extracts the installed package's `g49-a.tar.gz`. The working directory
   is `OUTPUT/.work` by default or `OUTPUT` with `--keep-intermediates`.
2. [g49_schedule.install](../src/cog4d/runtime/g49_schedule.py) reads the
   frozen shell scripts and writes parallel variants beside them. Follow
   `multi_object/parallel_predict.sh` into
   `multi_object/goal50_20261216/parallel_after.sh`. For device assignment,
   see [g49_parallel.py](../src/cog4d/runtime/g49_parallel.py). Generated
   file hashes appear under `scheduler` in `OUTPUT/manifest.json`.
3. The launcher runs the workers inside bubblewrap. In a default run,
   [g49_outputs.py](../src/cog4d/runtime/g49_outputs.py) publishes and verifies
   each trial before releasing scratch space. See the [output layout](multi-object.md#read-the-results).

The [worker index](../multi_object/README.md) links to selected sources in
`multi_object/workers/`. Editing a reading copy or the general solver in
`src/cog4d/grounding/` leaves the archived prediction code unchanged.
Some checkout files also serve the standalone scorer.

## Inspect and test a change offline

Use a clean Python 3.11 environment at the repository root. Choose a new
extraction path each time. These commands require no models or dataset.

```bash
python -m pip install '.[dev]'
python multi_object/check.py --extract outputs/source
PYTHONPATH=src python - <<'PY'
from pathlib import Path
from cog4d.runtime.g49_schedule import install

code = Path("outputs/source/multi_object")
for name in install(code, "0,1,2,3,4,5,6,7", 1):
    print(name)
PY
bash -n outputs/source/multi_object/parallel_predict.sh
PYTHONPATH=src python -m pytest -q tests/unit/test_schedule_templates.py tests/unit/test_multi_object_parallel.py
```

Compare `predict.sh` with `parallel_predict.sh` in the extraction. If a
template marker is missing or ambiguous, check the frozen script and the
replacement in `g49_schedule.py`. Keep the uniqueness checks so a changed
template fails before launching jobs. Reinstall the package after launcher
edits before using the installed CLI.

To test the worker solver, point Python at the extracted package. For a
solver experiment, edit only a disposable extraction and repeat this test.

```bash
PYTHONPATH=outputs/source/multi_object/round3/src python -m pytest -q tests/unit/test_grounding_regression.py
```

Each fresh CLI run extracts its own snapshot. Shipping a worker change
requires a new versioned [snapshot and digest](multi-object.md#frozen-code-and-worker-compatibility)
and fresh measurements. For reviewed launcher changes, run
`python scripts/verify_release.py --update-runtime-pins`, inspect the
[pin diff](../configs/multi-object/runtime-updates.json), then run
`python scripts/verify_release.py`. Preserve the original measurement
inventory. The [CPU workflow](../.github/workflows/cpu.yml) also checks a
built wheel. These checks do not run GPU inference.

## Diagnose a run

- **Interrupted prediction.** Start with `predictions.log` and `steps/*.log`
  under the affected trial. Keep `.work/` intact. Once the job stops,
  [resume with the original options](multi-object.md#resume-an-interrupted-run).
  [g49_resume.py](../src/cog4d/runtime/g49_resume.py) selects the restart
  point and [g49_scenes.py](../src/cog4d/runtime/g49_scenes.py) verifies
  reusable sequences. If code or inputs changed, use a fresh destination.
- **Scoring.** `evaluate` runs the extracted evaluator and
  [g49_metrics.py](../src/cog4d/runtime/g49_metrics.py) builds `summary.json`.
  [Standalone scoring](data.md#score-saved-predictions) runs this checkout's
  [evaluator](../benchmark/evaluate.py). Use `score outputs/predictions --check-only`
  with the wrapper to diagnose missing inputs. Compare scores against the
  release evaluation data. The paper used different reference surfaces.
- **Timing.** For comparison with [run.json](../results/multi-object/8-gpu/run.json),
  measure from the first RGB front-end `started.json` to `predictions.done`.
  This interval includes waits and retries. Report setup and scoring separately.
  Parallel stages overlap, so summing their durations overcounts wall time.
