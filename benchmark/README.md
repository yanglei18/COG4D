# Multi-Object benchmark

## Repeatability across two runs

Each run started from the same 991 camera-1 RGB frames and used the same seed. We evaluated 15 tracks and 1,939 object-frames per run. The table reports F-scores as fractions.

| Run | Full-surface OA @ 1 cm | Visibility-filtered OA @ 1 cm | SG @ 3 cm |
| --- | ---: | ---: | ---: |
| 1 | 0.82074 | 0.89804 | 0.90415 |
| 2 | 0.82078 | 0.89807 | 0.90336 |
| Mean | **0.82076** | **0.89805** | **0.90376** |
| Sample SD | 0.00003 | 0.00002 | 0.00056 |

Both runs use the [Multi-Object evaluation data](../docs/data.md#evaluation-data) we rebuilt for this release. The [paper](https://yanglei18.github.io/COG4D-project/#results) used different reference surfaces. The first OA column covers the full surface. The second uses a stronger alignment and filters surface samples by visibility. Both columns use the same predictions and share a single SG evaluation.

## Recompute the published statistics

Run from the repository root with Python 3.9 or later. The report uses only
the standard library and the two adjacent JSON records and SHA-256 files.

```sh
python3 benchmark/report.py
python3 benchmark/report.py --all-groups
python3 -B -m unittest discover -s benchmark
```

The report checks both file hashes, the protocol and the ordered list of
1,939 object-frame keys. Each record stores precision and recall. The report
computes the harmonic mean per frame, then averages frames within each object,
objects within each sequence, and finally the seven sequences. Missing
predictions score zero. An OA alignment failure leaves the SG score intact.
The two repeats have equal weight. Sample SD uses a denominator of one.
The `n` column always gives the number of object-frames per repeat.

## Score your own predictions

If you have already run `predict`, follow [Score saved predictions](../docs/data.md#score-saved-predictions).
It uses the renderer built during reconstruction and the SAM 3D environment.
For a new run, [`evaluate`](../docs/multi-object.md#run) reconstructs the seven
sequences from RGB and scores them in one command.

The evaluator checks the input files before fitting the geometry. It writes
`evaluation/align.json` and `evaluation/scores.json` in the trial directory
and prints the overall F-scores. It keeps any previous evaluation intact.

See the [recorded runs](../results/README.md) for timings, per-sequence
scores and the measurements behind each result.
