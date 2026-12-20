# Multi-Object dataset and evaluation data

[COG4D](../README.md) · [Multi-Object reconstruction](multi-object.md) · [Benchmark](../benchmark/README.md)

| Goal | What you need |
| --- | --- |
| Recompute the eight-GPU result and compare the two earlier runs | Run `python3 scripts/verify_release.py` from the repository root. The score records are included. |
| Reconstruct all seven sequences | The original camera 1 RGB frames below, plus the [environment and weights](multi-object.md#prepare-the-inputs). |
| Score new predictions | The prediction files, synchronized depth from cameras 0–3 and the [evaluation data](#evaluation-data). |

## Download Multi-Object

Open the [4D Primitive-Mâché (4DPM) data section](https://github.com/makezur/4D_PM#data)
and download [4dpm_data.zip from Google Drive](https://drive.google.com/file/d/10F5RZIgZOi9mBwyAEt26UIYcFPLN-pzs/view?usp=sharing).
The archive used for setup was 8,050,974,327 bytes. Keep the original PNGs
and directory names, including the spelling `pyriamid_spin`.

From the directory containing the ZIP, test it and extract into a fresh
directory. Locate the sensor root by looking for the first frame of `ball`.

```sh
unzip -tq 4dpm_data.zip && unzip -q 4dpm_data.zip -d 4dpm_data
find "$PWD/4dpm_data" -path '*/ball/unpacked/unpack_cam_1_sync/color/00000.png'
```

Set `SENSOR` to the absolute path **immediately above** `ball/` in the
printed path. All seven sequence directories must be siblings.

```sh
export SENSOR=/absolute/path/to/parent/of/ball
```

| Directory under `$SENSOR` | Frames | First and last RGB files (inclusive) |
| --- | ---: | --- |
| `ball` | 151 | `00000.png` – `00150.png` |
| `box_spin` | 151 | `00000.png` – `00150.png` |
| `multi_obj` | 140 | `00000.png` – `00139.png` |
| `multi_obj_ball` | 90 | `00000.png` – `00089.png` |
| `pan` | 151 | `00000.png` – `00150.png` |
| `pyriamid_spin` | 150 | `00000.png` – `00149.png` |
| `spin` | 158 | `00000.png` – `00157.png` |
| **Total** | **991** | |

## Verify the RGB files

From the repository root, compare the original PNG bytes against the
[frame hashes](../multi_object/round3/seven.json) before running inference.
This check needs only Python. Re-encoding a PNG can change its SHA-256
even if the decoded pixels match.

```sh
python3 - "$SENSOR" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
scenes = json.loads(Path("multi_object/round3/seven.json").read_bytes())["scenes"]
count = 0
for name, meta in scenes.items():
    folder = root / name / "unpacked/unpack_cam_1_sync/color"
    for i, expected in enumerate(meta["input_rgb_hashes"]):
        path = folder / f"{i:05d}.png"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {path}")
        count += 1
if len(scenes) != 7 or count != 991:
    raise SystemExit("Unexpected frame inventory")
print("Verified 991 camera 1 RGB files across 7 sequences.")
PY
```

<a name="reference-a"></a>

## Evaluation data

The [Multi-Object evaluation data](https://github.com/yanglei18/COG4D/archive/refs/tags/reference-a-v1.tar.gz)
include reference point clouds, masks and camera poses for all seven sequences.
We rebuilt the reference surfaces for this release, so they differ from those
used in the paper. The [4DPM dataset](#download-multi-object) supplies the RGB
and depth images. You only need the evaluation data to compute scores.

Download and verify the files without signing in.

```bash
export EVAL_DATA="$WORK/multi-object-eval"
python scripts/download_reference.py --resources "$EVAL_DATA"
python scripts/check_reference.py --resources "$EVAL_DATA" --sensor "$SENSOR"
```

The archive is about 147 MiB. Allow 600 MiB for download and extraction.
To use a downloaded copy, add `--archive /path/to/archive.tar.gz` to
the first Python command. To recheck installed files offline, add `--check-only`
instead. The downloader checks the pinned manifest and all 10,173 file hashes.
The [data tag](https://github.com/yanglei18/COG4D/tree/reference-a-v1)
contains constant-gray geometry, binary masks, camera poses, scales and
evaluation metadata. Only the poses are needed from each camera NPZ.

Keep the extracted directory structure intact.

| Under `$EVAL_DATA` | Required contents |
| --- | --- |
| `goal23_20261215/` | `paired/COG4D-Multi-Object-pseudoGT-v0.1/A/gt_manifest.json`, 1,939 object clouds, seven static anchors and `MaskExport/masks/index.json` with the linked nonempty masks |
| `goal49_20261216/` | `rig/rig.json` and `reference/hybrid.json` |
| `goal05_20261215/reference/` | Seven `replay/<scene>.json` files and 991 camera NPZ/scale JSON pairs across `run6` through `run9` |

The evaluator also reads 2,756 depth PNGs for 689 multi-object frames
from `$SENSOR/<scene>/unpacked/unpack_cam_<0..3>_sync/depth/<frame>.png`.
Keep these files for evaluation. Reconstruction uses camera 1 RGB only.

The second command checks the reference manifest, clouds, camera records,
scale fields, relevant masks and depth files before GPU inference.
The frozen SHA-256 of `gt_manifest.json` is
`653352a519bb04aa181a90aad78f93be12a8a92d34df5b649b2a576dd8a574ea`.
The public bundle also pins the replay manifests and scale sidecars.
For provenance, the [export script](../scripts/package_reference.py)
shows exactly which fields the authors retained from the original archives.
Reproducing the benchmark only requires the public download and sensor data.

## Score saved predictions

First [download the evaluation data](#evaluation-data) and set `EVAL_DATA` as shown above.
To score an existing prediction-only run, use the evaluator and compiled
renderer inside the output directory created by the [runner](multi-object.md#run).
For example, if the output directory was `$WORK/predictions`, run

```sh
OUT="$WORK/predictions"
PREDICTIONS="$OUT/multi_object/goal50_20261216/r1"
"$SAM3D/bin/python" "$OUT/benchmark/evaluate.py" "$PREDICTIONS" --resources "$EVAL_DATA" --sensor "$SENSOR" --check-only
```

This checks the manifests and linked files without computing scores.
Remove `--check-only` to evaluate the trial once. The scorer refuses
to overwrite a previous evaluation.
