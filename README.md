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

**COG4D reconstructs moving objects from a single RGB video.** It estimates each object's complete 3D shape, including surfaces hidden from the camera, and tracks how that shape moves through the scene.

<p align="center">
  <a href="https://yanglei18.github.io/COG4D-project/assets/preview.mp4?v=8.0"><strong>▶ Watch (0:30)</strong></a> &nbsp;·&nbsp;
  <a href="https://yanglei18.github.io/COG4D-project/?scene=box#explorer">Explore in 4D</a>
</p>

<a href="https://yanglei18.github.io/COG4D-project/assets/preview.mp4?v=8.0"><img src="assets/readme/preview.webp" width="100%" alt="Watch the 30-second comparison. The same box turns in both views. Its estimated size grows by 19.4% on the left and stays constant with COG4D on the right."></a>

**The box turns, but it shouldn’t grow.** In this [replay](https://yanglei18.github.io/COG4D-project/#grounding), the frame-wise estimate of its size grows by **19.4%** from frame 28 to 36. COG4D fits one scale for the whole track, so only the pose changes.

<p align="center">
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#multi-object-results">Results</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## Explore the reconstructions

Each clip shows the input video on the left and our reconstruction on the right. **Click a clip** to explore the scene from another angle or follow an object's trajectory.

<p align="center">
  <a href="https://yanglei18.github.io/COG4D-project/?scene=push&amp;paths=1#explorer"><img src="assets/readme/push.webp" width="49%" alt="Tabletop push. A gripper pushes a box across a book as the ball rolls away."></a>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=plush&amp;paths=1#explorer"><img src="assets/readme/plush.webp" width="49%" alt="Toy pickup. The robot moves one of two similar toys into a basket."></a><br>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=shuttle#explorer"><img src="assets/readme/shuttle.webp" width="49%" alt="Shuttlecock. The shape emerges from the tube as the hand lifts it."></a>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=crossing&amp;paths=1#explorer"><img src="assets/readme/crossing.webp" width="49%" alt="City traffic. A silver sedan pulls ahead of a dark SUV."></a>
</p>

<details>
<summary>Turntable · RGB input, visible points and completed objects</summary>

<a href="https://yanglei18.github.io/COG4D-project/?demo=spin&amp;view=spatial#demos"><img src="assets/readme/turntable.webp" width="100%" alt="A can, a box and a ball rotate together. The three synchronized views show the RGB input, visible 3D points and completed objects."></a>

</details>

[All demos](https://yanglei18.github.io/COG4D-project/#demos) · [Three-minute overview with English and Chinese captions](https://yanglei18.github.io/COG4D-project/?v=7.0#overview) · [1080p video](https://yanglei18.github.io/COG4D-project/assets/overview.mp4?v=7.0)

## How it works

In [frame 28](https://yanglei18.github.io/COG4D-project/?fit=28#grounding), the gripper hides part of the box. Fitting that frame alone selects match set **B**. With clearer views later in the video, COG4D selects **C** from the same three candidates. This is how the rest of the track helps resolve an ambiguous view.

[![COG4D pipeline from the paper. Scene decomposition and object completion feed the correspondence and trajectory solver.](assets/readme/framework.png)](https://yanglei18.github.io/COG4D-project/#method)

1. **Track each object.** SAM 3 follows the object through the video. Scene pointmaps tell us where its visible pixels lie in 3D.
2. **Recover its shape.** We [select a clear view](multi_object/round3/src/cog4d/decomposition/reference_selection.py) of the object and use SAM 3D to predict its complete geometry.
3. **Fit the shape to the video.** MASt3R matches rendered views of the object to the video frames. Each rendered pixel points back to the 3D model, so we can [pair points on the model with points in the scene](multi_object/round3/src/cog4d/correspondence/lifting.py). The [solver](multi_object/round3/src/cog4d/grounding/optimizer.py) alternates between choosing these matches and refining the object's scale and trajectory.

On Multi-Object, keeping the completed shapes and candidate matches fixed, track-level joint grounding raises the scene-grounded F-score from **0.6770 to 0.8939** ([paper, Table 3](https://yanglei18.github.io/COG4D-project/assets/COG4D.pdf)).

## Multi-Object results

In our [paper](https://yanglei18.github.io/COG4D-project/assets/COG4D.pdf), we compared COG4D with five other methods using the same RGB view for each of the seven Multi-Object sequences.

| Method | OA Acc. ↑ | OA Recall ↑ | OA F-score ↑ | SG Acc. ↑ | SG Recall ↑ | SG F-score ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| π³ foreground | 0.8837 | 0.3707 | 0.5071 | 0.4770 | 0.4940 | 0.4722 |
| St4RTrack | 0.3585 | 0.6792 | 0.4630 | 0.4584 | 0.5182 | 0.4605 |
| 4DPM | 0.7195 | **0.9000** | 0.7948 | 0.7917 | 0.7008 | 0.7298 |
| POMATO | 0.4668 | 0.8071 | 0.5864 | 0.5989 | 0.6335 | 0.5875 |
| Trace Anything | 0.3773 | 0.6946 | 0.4817 | 0.7815 | 0.6370 | 0.6693 |
| **COG4D (Ours)** | **0.9420** | 0.8946 | **0.9174** | **0.8911** | **0.8967** | **0.8939** |

**Object-aligned (OA, 1 cm)** measures shape after aligning each object to its reference. **Scene-grounded (SG, 3 cm)** also captures errors in the object's scale and pose within the scene.

## Quick start

We've included the object prompts and settings for all seven **Multi-Object** sequences. On eight RTX 3090s, [reconstructing all 991 frames took about two hours](results/g49-a-8gpu/run.json).

```bash
git clone --depth 1 https://github.com/yanglei18/COG4D.git
cd COG4D
```

1. [Set up the Linux environment](docs/environment.md) with Python 3.11 and CUDA.
2. [Download the model weights](docs/models.md). SAM 3 and SAM 3D Objects each require access approval.
3. [Download Multi-Object](docs/data.md#download-multi-object) and set `SENSOR` to the folder containing the seven sequences.

### Reconstruct from RGB

Once you've set the paths in the guides above, check your setup and run reconstruction.

```bash
bash scripts/run_g49_a.sh check "$WORK/preflight"
bash scripts/run_g49_a.sh predict "$WORK/predictions"
```

You'll find the meshes and trajectories under `$WORK/predictions`. The [output guide](docs/g49-a.md#read-the-results) explains how to read them.

### Evaluate on Multi-Object

The [per-sequence results for this release](results/g49-a-public/README.md) use depth from all four cameras and [Reference A](docs/data.md#reference-a), our rebuilt evaluation set.

If you've already run `predict`, [score your predictions directly](docs/data.md#reference-a). To reconstruct and score the dataset in one run, use `evaluate` in place of `predict`.

```bash
export REFERENCE_A="$WORK/reference-a-v1"
python scripts/download_reference.py --resources "$REFERENCE_A"
bash scripts/run_g49_a.sh evaluate "$WORK/scored"
```

You'll find the scores in `$WORK/scored/summary.json`.

## License and acknowledgments

COG4D is released under the [MIT License](LICENSE). See [third-party licenses](LICENSES.md) for the models, datasets and dependencies.

We thank the teams behind 4DPM, π³, Pi3X, MoGe, SAM 3, SAM 3D Objects, DINOv2, MASt3R and DUSt3R.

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
