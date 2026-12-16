# Multi-Object G49-A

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

Original OA measures the full surface at 1 cm. Diagnostic OA uses the stronger
fit and a visibility filter at the same threshold. Both share SG at 3 cm.
All values are fractions. These records support statistical verification only.
They cannot reproduce inference, surface sampling, alignment or visibility.

## Evaluate fixed predictions with local reference data

This optional CPU evaluator requires the complete G49-A assets. The published
score records do not include the meshes, static clouds, pseudo-ground truth,
camera replay files, masks or sensor depth images. RGB videos alone are
insufficient. Supply only trusted local inputs. No assets are downloaded.

Use Linux with Python 3.11+, NumPy, SciPy, OpenCV and the dependencies of
the frozen wheel. Keep assertions enabled. The scorer uses 12 forked workers.
Build the rasterizer in the frozen code tree if needed.

```sh
python3 -m pip install multi_object/goal22_20261215/package/*.whl 'scipy>=1.11,<2' opencv-python-headless
python3 multi_object/build_renderer.py
```

The build checks the pinned C++ source and records the local binary digest.
The evaluator verifies this digest and flags any difference from the historical
Linux binary. The original build used Ubuntu GCC 9.4.0.

Supply the following directory trees.

| Root | Required relative paths |
| --- | --- |
| `PREDICTIONS` | `fixed_R.json` with stage `G43+guided_to_fixed_R` and the referenced mesh files, plus `goal18_20261215/depth/lock.json` and seven scene NPZ files with `hybrid_global` arrays of shape (10000, 3) |
| `RESOURCES` | `goal23_20261215/paired/COG4D-Multi-Object-pseudoGT-v0.1/A/gt_manifest.json` and 1,946 linked point clouds including seven static anchors |
| `RESOURCES` | `goal23_20261215/MaskExport/masks/index.json` and nonempty masks used for multi-object frames |
| `RESOURCES` | `goal49_20261216/rig/rig.json` and `goal49_20261216/reference/hybrid.json` |
| `RESOURCES` | `goal05_20261215/reference/replay/<scene>.json` and 991 NPZ/JSON pairs under `goal05_20261215/reference/run{6,7,8,9}/<scene>/` |
| `MULTI_CAM_DATASET` | 2,756 depth PNGs for 689 multi-object frames under `<scene>/unpacked/unpack_cam_<0..3>_sync/depth/<frame>.png` |

```sh
python3 benchmark/evaluate.py PREDICTIONS --resources RESOURCES --sensor MULTI_CAM_DATASET --check-only
python3 benchmark/evaluate.py PREDICTIONS --resources RESOURCES --sensor MULTI_CAM_DATASET
```

Use `--list` in place of `--check-only` for a relative input checklist.
Both modes stop at the first invalid input. They verify file presence,
linked SHA-256 digests and manifest fields without running the scorer.
Replay metadata and scale sidecars lack independent frozen hashes.
Array decoding, geometry checks and execution of the compiled kernel happen
only during evaluation. The scorer creates `PREDICTIONS/evaluation/align.json`
and `scores.json` and prints the overall F-scores. It refuses to reuse an
existing evaluation directory. New scores stay separate from the released repeats.
