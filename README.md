<h1 align="center"><img src="assets/readme/mark.svg" width="34" alt=""> COG4D</h1>

<p align="center">
  <strong>Beyond Observed Surfaces</strong><br>
  Grounding Complete Object Geometry in 4D Scene Reconstruction<br>
  <strong>AAAI 2027</strong>
</p>

<p align="center">
  Lei&nbsp;Yang<sup>1</sup> &nbsp; Yingchen&nbsp;Tian<sup>2</sup> &nbsp; Li&nbsp;Wang<sup>3</sup> &nbsp; Ziying&nbsp;Song<sup>1</sup> &nbsp; Shaoqing&nbsp;Xu<sup>4</sup><br>
  Haibao&nbsp;Yu<sup>5</sup> &nbsp; Jiahuan&nbsp;Zhang<sup>6</sup> &nbsp; Kaicheng&nbsp;Yu<sup>6,*</sup>&nbsp;&nbsp;&nbsp;Chen&nbsp;Lv<sup>1,*</sup>
</p>

<p align="center">
  <sub>¹ Nanyang Technological University &nbsp; ² Huazhong University of Science and Technology</sub><br>
  <sub>³ Beijing Institute of Technology &nbsp; ⁴ Xiaomi Corporation</sub><br>
  <sub>⁵ The University of Hong Kong &nbsp; ⁶ Westlake University</sub><br>
  <sub>* Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://yanglei18.github.io/COG4D-project/"><img src="assets/readme/project.svg" alt="Project page"></a>
  <a href="https://yanglei18.github.io/COG4D-project/assets/COG4D.pdf"><img src="assets/readme/paper.svg" alt="Paper and supplementary material"></a>
  <a href="https://yanglei18.github.io/COG4D-project/?v=7.0#overview"><img src="assets/readme/video.svg" alt="Watch the three-minute COG4D V7.0 film with English or Chinese captions"></a>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=spin&amp;paths=1#explorer"><img src="assets/readme/explorer.svg" alt="Open the interactive 4D Explorer"></a>
</p>

**COG4D reconstructs moving objects from a single RGB video.** It estimates a complete 3D shape for each tracked object, then places that shape back into the scene as the object moves.

<a href="https://yanglei18.github.io/COG4D-project/?demo=spin&amp;view=spatial#demos"><img src="assets/readme/turntable.webp" width="100%" alt="A can, a box and a ball rotate together. The three synchronized views show the RGB input, visible 3D points and completed objects."></a>

<p align="center">
  <a href="https://yanglei18.github.io/COG4D-project/?scene=spin#explorer"><strong>Rotate this scene in 4D</strong></a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="benchmark/README.md">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## Explore the reconstructions

Each clip pairs the input video on the left with the reconstruction on the right. **Click a clip** to change the viewpoint, step through time or follow an object's trajectory.

<p align="center">
  <a href="https://yanglei18.github.io/COG4D-project/?scene=push&amp;paths=1#explorer"><img src="assets/readme/push.webp" width="49%" alt="Tabletop push. A gripper pushes a box across a book as the ball rolls away."></a>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=plush&amp;paths=1#explorer"><img src="assets/readme/plush.webp" width="49%" alt="Toy pickup. The robot moves one of two similar toys into a basket."></a><br>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=shuttle#explorer"><img src="assets/readme/shuttle.webp" width="49%" alt="Shuttlecock. The shape emerges from the tube as the hand lifts it."></a>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=crossing&amp;paths=1#explorer"><img src="assets/readme/crossing.webp" width="49%" alt="City traffic. A silver sedan pulls ahead of a dark SUV."></a>
</p>

[Browse all demos](https://yanglei18.github.io/COG4D-project/#demos) · [Watch the three-minute film with English or Chinese captions](https://yanglei18.github.io/COG4D-project/?v=7.0#overview) · [V7.0 MP4 · 1080p](https://yanglei18.github.io/COG4D-project/assets/overview.mp4?v=7.0)

## How it works

When a box turns edge-on, the camera sees only a narrow strip. Several poses may explain that strip. COG4D uses the **same shape and scale across the track**, so clearer views help decide which matches to trust in a partially occluded frame.

[![COG4D pipeline from the paper. Scene decomposition and object completion feed the correspondence and trajectory solver.](assets/readme/framework.png)](https://yanglei18.github.io/COG4D-project/#method)

1. **Separate objects from the scene.** SAM 3 tracks object masks. Scene pointmaps give the visible pixels a 3D position.
2. **Complete each object.** SAM 3D uses a [reference frame](multi_object/round3/src/cog4d/decomposition/reference_selection.py) to predict a complete shape in the object's own coordinate system.
3. **Ground the shape over time.** MASt3R matches the observed object to rendered views of its shape. [Render indices and pointmaps](multi_object/round3/src/cog4d/correspondence/lifting.py) turn these matches into 3D point pairs. The [track-level solver](multi_object/round3/src/cog4d/grounding/optimizer.py) alternates between selecting correspondences and refining a shared scale and the pose at each supported frame.

[Compare frame-wise and track-level fits](https://yanglei18.github.io/COG4D-project/#grounding) · [Inspect the candidate matches for frame 28](https://yanglei18.github.io/COG4D-project/?fit=28#grounding)

## Quick start

The [G49-A eight-GPU release](https://github.com/yanglei18/COG4D/tree/g49-a-8gpu-v1.1) reproduces our **Multi-Object** setup. It includes the RGB reconstruction driver, seven sequence configurations, evaluation code and object-frame scores. [Reference A](docs/data.md#reference-a) is available as a separate public download. Start with the CPU check if you just want to inspect the results.

```bash
git clone --depth 1 --branch g49-a-8gpu-v1.1 https://github.com/yanglei18/COG4D.git
cd COG4D
python3 scripts/verify_release.py
```

The check uses the Python standard library. It validates the frozen package files and recomputes the table below from saved measurements. No GPU, dataset or checkpoint is required.

### Reconstruct from RGB

1. [Install the driver and GPU environments](docs/environment.md). The setup helper checks out the six model repositories, applies the recorded patches and verifies the files. **No local SAM4D project is required.**
2. [Request model access and download the weights](docs/models.md). The downloader verifies 19 files. Apply separately for SAM 3 and SAM 3D Objects.
3. [Download Multi-Object](docs/data.md#download-multi-object) and point `SENSOR` at the seven sequence directories. The input is 991 camera 1 RGB frames. Keep the four synchronized depth streams for scoring.

With the paths exported in those guides, run from the repository root on Linux.

```bash
bash scripts/run_g49_a.sh check   "$WORK/preflight"
bash scripts/run_g49_a.sh predict "$WORK/predictions"
```

The final mesh and pose manifest is `$WORK/predictions/multi_object/goal50_20261216/r1/fixed_R.json`. Keep the linked files alongside it.

### Reproduce the evaluation

For **one fresh run with scoring**, use these commands **instead of** the `predict` command above. If you already have predictions, [score them directly](docs/data.md#reference-a) to avoid rerunning inference.

```bash
export REFERENCE_A="$WORK/reference-a-v1"
python scripts/download_reference.py --resources "$REFERENCE_A"
bash scripts/run_g49_a.sh evaluate "$WORK/scored"
```

The downloader verifies every resource. The evaluator writes object-frame scores to `$WORK/scored/multi_object/goal50_20261216/r1/evaluation/scores.json` and the aggregate results to `$WORK/scored/summary.json`. This release uses a development reference that differs from the paper's reference.

[Full commands and outputs](docs/g49-a.md) · [Model files](docs/models.md#manual-download-map) · [Reference A access](docs/data.md#reference-a) · [License terms](LICENSES.md)

## Multi-Object results on Reference A

Each run starts from RGB and covers **7 sequences, 15 objects and 1,939 object-frames**. Scores are F-scores on the rebuilt development reference A. The paper used different reference geometry.

| Configuration | Full-surface OA @ 1 cm | Diagnostic OA @ 1 cm | SG @ 3 cm |
| --- | ---: | ---: | ---: |
| [Earlier G49-A runs](benchmark/README.md), mean of two | 0.82076 | 0.89805 | 0.90376 |
| [Frozen eight-GPU run](results/g49-a-8gpu/summary.json), one run | **0.82084** | **0.89825** | **0.90232** |
| [Clean installation with public Reference A](results/g49-a-public/README.md), one run | 0.82163 | 0.89773 | 0.90339 |

Full-surface OA uses the original object-aligned scoring procedure. Diagnostic OA applies stronger alignment and visibility filtering to the same predictions. SG measures placement in the scene. We average frames within each object, then objects within each sequence, then the seven sequences.

On **8 × RTX 3090**, the measured run took **1 h 59 min 29 s** from the first RGB stage to the final predictions, or **7.23 s per RGB frame** averaged over the dataset. This includes pipeline waits and excludes setup and evaluation. It measures offline throughput. See the [timing record](results/g49-a-8gpu/run.json) and [per-sequence and per-object comparison](results/g49-a-8gpu/comparison.csv).

### What is frozen

G49-A uses the Multi-Object prompts, reference-frame choices and recovery policies. It combines Pi3X, π³ and MoGe estimates, keeps MASt3R resident and schedules jobs across eight GPUs. The network processes one pair per forward pass. The [reproduction guide](docs/g49-a.md) explains these choices and the differences from the paper. The [gallery](https://yanglei18.github.io/COG4D-project/#demos) also includes scenes outside this benchmark.

The existing `multi_object/` directory contains the earlier worker scripts. Use the top-level driver above for the standalone release. It stages the pinned worker snapshot and supplies the required adapters automatically.

## License and acknowledgments

We release original COG4D code under [MIT](LICENSE). The [third-party terms](LICENSES.md) cover backend patches and linked dependencies. Some models restrict commercial use. We thank the teams behind 4DPM, π³, Pi3X, MoGe, SAM 3, SAM 3D Objects, DINOv2, MASt3R and DUSt3R.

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
