# Multi-Object results from a clean installation

We cloned [the frozen code](https://github.com/yanglei18/COG4D/tree/327efaeda9b4fb34193ceeff9496962c48d1ebf8)
over HTTPS, built three new Python 3.11.15 environments and extracted the
original camera 1 frames from the Multi-Object archive. We reused the
19 verified model files and configuration entries. All predictions were
generated from RGB. We scored them separately using the [Multi-Object evaluation data](../../docs/data.md#evaluation-data)
and the four synchronized depth streams. The reconstruction package and
evaluator are unchanged in [v1.1](https://github.com/yanglei18/COG4D/tree/g49-a-8gpu-v1.1).

The run used seed 0, trial r1 and MASt3R batch size 1. It began on eight
RTX 3090s. Other jobs occupied devices during matching. We resumed from
verified outputs of this run, reran incomplete matches and finished the
remaining solver stages on two cards. The elapsed time of 4 h 41 min 51 s
includes preflight, interruptions and 12 min 43 s of evaluation. Use the
[dedicated eight-GPU run](../g49-a-8gpu/run.json) for throughput.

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

The evaluator recorded zero failed observations. Both OA columns use the
same predictions. Diagnostic OA uses stronger alignment and visibility
filtering. We rebuilt the reference surfaces for this release. They differ from those used in the paper.

Run `python3 scripts/verify_release.py` from the repository root to recompute
the aggregates from [object-frame measurements](rows.json) and check them
against the [summary](summary.json). The summary also contains the prediction,
alignment and score file hashes. See the [environment guide](../../docs/environment.md)
for the recorded package versions.
