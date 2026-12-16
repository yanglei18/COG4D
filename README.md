# COG4D

**Beyond Observed Surfaces: Grounding Complete Object Geometry in 4D Scene Reconstruction**  
AAAI 2027

Lei Yang, Yingchen Tian, Li Wang, Ziying Song, Shaoqing Xu, Haibao Yu, Jiahuan Zhang, Kaicheng Yu, Chen Lv

[Project page](https://yanglei18.github.io/COG4D-project/) · [Paper and supplement](https://yanglei18.github.io/COG4D-project/assets/COG4D.pdf) · [Three-minute video](https://yanglei18.github.io/COG4D-project/#overview) · [4D Explorer](https://yanglei18.github.io/COG4D-project/?scene=plush&paths=1#explorer)

COG4D reconstructs moving objects from a single RGB video. It completes each tracked object once and uses a shared scale across frames. The estimated trajectory helps select which 3D matches to trust when only part of an object is visible.

## Explore the results

- [Compare the input, observed points and completed meshes](https://yanglei18.github.io/COG4D-project/?demo=spin&view=spatial#demos) as three objects turn together.
- [Follow two similar toys](https://yanglei18.github.io/COG4D-project/?demo=plush#demos) as a robot moves one into a basket.
- [Inspect the matching decision](https://yanglei18.github.io/COG4D-project/?fit=27#grounding) when the camera sees only the narrow side of a box.

The [project website](https://github.com/yanglei18/COG4D-project) includes selected Pi3X demonstrations with additional pose refinement. The paper reports the π³ experiments.

## Multi-Object release

This release covers the seven Multi-Object sequences. It includes the [G49-A reconstruction pipeline](multi_object/README.md), [evaluation code](benchmark/evaluate.py) and object-frame measurements from two complete RGB runs. G49-A keeps the prompts, reference frames and track-specific recovery settings used on these sequences. We have not validated this configuration on other datasets.

**Check the results locally.** With Python 3.9 or later, run the following from this repository. No GPU, model download or dataset is needed to recompute the aggregate scores.

```sh
python3 benchmark/report.py
python3 benchmark/report.py --all-groups > multi_object_scores.csv
```

### Repeatability on reference A

Each run started from the same 991 camera-1 RGB frames and used the same seed. We evaluated 15 tracks and 1,939 object-frames per run. The table reports F-scores as fractions.

| Run | Full-surface OA @ 1 cm | Visibility-filtered OA @ 1 cm | SG @ 3 cm |
| --- | ---: | ---: | ---: |
| 1 | 0.82074 | 0.89804 | 0.90415 |
| 2 | 0.82078 | 0.89807 | 0.90336 |
| Mean | **0.82076** | **0.89805** | **0.90376** |
| Sample SD | 0.00003 | 0.00002 | 0.00056 |

**How to read these numbers.** We rebuilt reference A for development. It differs from the reference used in the paper. The first OA column uses the original full-surface scoring method. The second uses a stronger alignment and filters surface samples by visibility. Both columns use the same predictions and share a single SG evaluation. These two runs measure repeatability on A and cannot establish reproduction of the paper's OA or SG scores.

### Run the pipeline

- [Reconstruction from RGB](multi_object/README.md) describes the required models, external backend checkouts, data layout and single-trial command.
- [Evaluation and score records](benchmark/README.md) describes the separate reference assets needed to score new geometry. The repository includes the two sets of measurements. It omits the dataset, reference clouds, model weights and external model implementations.

The two runs used our original Linux environment. We checked the published path and device adaptations on CPU. We have not repeated GPU inference with this repackaged checkout.

## Citation

```bibtex
@inproceedings{yang2027cog4d,
  title     = {Beyond Observed Surfaces: Grounding Complete Object Geometry in {4D} Scene Reconstruction},
  author    = {Yang, Lei and Tian, Yingchen and Wang, Li and Song, Ziying and Xu, Shaoqing and
               Yu, Haibao and Zhang, Jiahuan and Yu, Kaicheng and Lv, Chen},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
