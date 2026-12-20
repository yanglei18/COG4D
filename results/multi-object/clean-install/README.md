# Multi-Object results from a clean installation

We cloned [COG4D](https://github.com/yanglei18/COG4D/tree/327efaeda9b4fb34193ceeff9496962c48d1ebf8),
created three Python 3.11.15 environments and extracted the original camera 1
frames from the 4DPM archive. We used the same model weights, seed 0 and a
MASt3R batch size of 1. After reconstruction, we scored the predictions with
the [evaluation data](../../../docs/data.md#evaluation-data) and depth from all
four cameras.

| Sequence | Object-frames | Full OA @ 1 cm | Diagnostic OA @ 1 cm | SG @ 3 cm |
| --- | ---: | ---: | ---: | ---: |
| ball | 151 | 0.85606 | 0.88814 | 0.96957 |
| box_spin | 151 | 0.91669 | 0.95923 | 0.96413 |
| multi_obj | 359 | 0.79569 | 0.90759 | 0.88219 |
| multi_obj_ball | 360 | 0.85097 | 0.89235 | 0.95296 |
| pan | 302 | 0.67229 | 0.79645 | 0.74504 |
| pyriamid_spin | 300 | 0.80364 | 0.88076 | 0.93429 |
| spin | 316 | 0.85604 | 0.95957 | 0.87555 |
| **Macro-average** | **1,939** | **0.82163** | **0.89773** | **0.90339** |

Both OA columns use the same predictions. Full OA covers the entire reference
surface. Diagnostic OA uses a stronger alignment and filters by visibility.
All 1,939 observations were scored without a failure. We rebuilt the reference
surfaces for this release, so these scores differ in scope from the paper's
[Multi-Object results](../../../README.md#multi-object-results).

The run started on eight RTX 3090s. When other jobs occupied the GPUs, we
resumed from the verified intermediate files, repeated incomplete matches
and finished the solver on two cards. The elapsed time of 4 h 41 min 51 s
includes preflight, interruptions and 12 min 43 s of evaluation. For timing,
see the [uninterrupted eight-GPU run](../8-gpu/run.json).

Run `python3 scripts/verify_release.py` from the repository root to recompute
the averages from [object-frame scores](rows.json) and compare them with
the [summary](summary.json). The [environment guide](../../../docs/environment.md)
lists the package versions.
