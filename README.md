# COG4D Reference A · Multi-Object v1

This tag contains the evaluation resources for the [G49-A reproduction](https://github.com/yanglei18/COG4D/blob/main/docs/data.md#reference-a).
The COG4D authors provide the derived annotations for research evaluation.
This development reference differs from the original paper reference.

Use the extracted directory that contains this README as `REFERENCE_A`.
Obtain the original [4DPM sensor data](https://github.com/makezur/4D_PM#data)
separately. We thank the 4DPM authors for collecting and sharing Multi-Object.
Their original RGB and depth images, model weights, other reference variants
and reconstruction predictions are excluded from this download.

The frozen evaluator reads 1,939 object clouds, seven static anchors, 6,234
binary masks for multi-object observations and 991 camera records. The
point clouds have constant gray color. Only the camera poses, frame indices,
pose file checksums and scale values needed by the evaluator are retained.
All 1,939 scores and the alignment output matched the original evaluator
files byte for byte when checked against the same frozen predictions.

The [code release](https://github.com/yanglei18/COG4D/tree/g49-a-8gpu-v1)
includes `scripts/check_reference.py`. The accompanying `reference-a.json`
lists byte counts and SHA-256 checksums for all 10,173 required files.
It has SHA-256 `44ad5101d171d4056b9618cd2376e04d58391f351b049805ee185d500117cb24`.
Keep this directory outside prediction inputs. Cite the COG4D and 4DPM
papers when reporting results. The MIT license for COG4D software does
not extend to the data.
