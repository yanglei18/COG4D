# Multi-Object results

Each run starts from the 991 RGB frames of camera 1. We score 15 object tracks
across seven sequences, for a total of 1,939 object-frame pairs per run.

| What would you like to check? | Where to look |
| --- | --- |
| How well does each sequence reconstruct? | [Per-sequence scores from a clean installation](multi-object/clean-install/README.md) |
| How long does reconstruction take? | [Stage timings on eight RTX 3090s](multi-object/8-gpu/run.json) |
| How much do the scores vary between runs? | [Two independent repeats with the same seed](../benchmark/README.md) |
| Which results appear in the paper? | [Comparison with five other methods](../README.md#multi-object-results) |

For local comparisons, use the [evaluation data](../docs/data.md#evaluation-data)
and compare the same column across runs. Full OA measures the whole reference
surface at 1 cm. Diagnostic OA uses a stronger alignment and a visibility
filter at 1 cm. SG measures scene placement at 3 cm. The paper used different
reference surfaces.

To recompute the scores from the saved precision and recall values, run the
following from the repository root. Neither command requires a GPU or the dataset.

```bash
python3 scripts/verify_release.py
python3 benchmark/report.py --all-groups
```
