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
[frame hashes](../multi_object/frames.json) before running inference.
This check needs only Python. Re-encoding a PNG can change its SHA-256
even if the decoded pixels match.

```sh
python3 - "$SENSOR" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
scenes = json.loads(Path("multi_object/frames.json").read_bytes())["scenes"]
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

The [Multi-Object evaluation data v1.0](https://github.com/yanglei18/COG4D/archive/refs/tags/multi-object-evaluation-v1.0.tar.gz)
include reference point clouds, masks and camera poses for all seven sequences.
We rebuilt the reference surfaces for this release, so they differ from those
used in the paper. The [4DPM dataset](#download-multi-object) supplies the RGB
and depth images. You only need the evaluation data to compute scores.

From the repository root, use the same `cog4d` environment and `SENSOR` as for
reconstruction. No sign-in is needed. The default location is
`~/cog4d-run/multi-object-eval`. Set `EVAL_DATA` to use another directory.

```bash
conda activate cog4d
python scripts/download_reference.py
python scripts/check_reference.py
```

The evaluation archive is about 147 MiB. Allow 600 MiB for download and extraction.
To use a downloaded copy, add `--archive /path/to/archive.tar.gz` to
the first Python command. To recheck installed files offline, add `--check-only`
instead. The downloader checks the pinned manifest and all 10,173 file hashes.
If you already have the evaluation data, keep your existing directory. The
files are unchanged and the installer also accepts earlier archives.

Keep the extracted files together. The evaluator reads three kinds of data.

| Source | Contents |
| --- | --- |
| Evaluation geometry | 1,939 object point clouds, seven static scene anchors and binary masks |
| Cameras | Camera rig, poses and scales for 991 frames across seven sequences |
| Original 4DPM archive | 2,756 depth PNGs covering the 689 frames with multiple objects, from cameras 0–3 |

The [input check](../scripts/check_reference.py) verifies the geometry, camera
records, masks and depth files. If a depth image is missing, check
`$SENSOR/<scene>/unpacked/unpack_cam_<0..3>_sync/depth/<frame>.png`.
The [export script](../scripts/package_reference.py) documents how we prepared
the evaluation data.

## Score saved predictions

After `predict`, [download the evaluation data](#evaluation-data) and keep
`SENSOR` set. Pass the output directory from your reconstruction to `score`.

```bash
bash scripts/run_multi_object.sh score outputs/predictions --check-only
bash scripts/run_multi_object.sh score outputs/predictions
```

The first command checks the input files. The second scores the saved meshes
and poses without rerunning the models. The launcher uses the evaluator from
this checkout and selects the correct Python dependencies automatically.

By default, `score` reads the first trial. Use `--trial 2` or `--trial 3` for
a repeated run. The evaluator writes `evaluation/align.json` and
`evaluation/scores.json` inside the trial directory and refuses to overwrite
a previous evaluation. The [combined run](multi-object.md#run) also produces
a top-level `summary.json`.
