# Multi-Object evaluation data v1.0

Use these files to evaluate [COG4D](https://github.com/yanglei18/COG4D)
on the seven Multi-Object sequences. Reconstruction uses camera 1 RGB.
Scoring also requires the original [4DPM depth images](https://github.com/makezur/4D_PM#data)
from all four cameras. We rebuilt the reference surfaces for this release,
so they differ from those used in the paper.

## Getting started

From the [code checkout](https://github.com/yanglei18/COG4D/tree/main),
follow the [dataset guide](https://github.com/yanglei18/COG4D/blob/main/docs/data.md#evaluation-data)
to set `WORK` and `SENSOR`. Then run

```bash
export EVAL_DATA="$WORK/multi-object-eval"
python scripts/download_reference.py --resources "$EVAL_DATA"
python scripts/check_reference.py --resources "$EVAL_DATA" --sensor "$SENSOR"
```

If you already extracted this archive, set `EVAL_DATA` to the directory
containing this README. The installer verifies the files in place.
Keep the directory structure intact and store it outside the reconstruction inputs.

## Contents

The archive includes 1,939 object point clouds, seven static anchors,
6,234 binary masks and 991 camera records, together with the metadata
needed for scoring. The point clouds use constant gray. The camera records
retain only the poses, frame indices, checksums and scale values needed by
the evaluator. The file `multi-object-evaluation.json` lists the sizes and
SHA-256 checksums of all 10,173 evaluation files.

We provide these derived annotations for research evaluation. We thank the
4DPM authors for collecting and sharing Multi-Object. Please cite COG4D and
4DPM when reporting results. The COG4D software license does not extend to
these data. Download the original RGB and depth images separately from 4DPM.
