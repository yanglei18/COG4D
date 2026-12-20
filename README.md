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
  <a href="https://yanglei18.github.io/COG4D-project/#overview"><img src="assets/readme/video.svg" alt="Watch the three-minute COG4D overview with English or Chinese captions"></a>
  <a href="https://yanglei18.github.io/COG4D-project/?scene=spin&amp;paths=1#explorer"><img src="assets/readme/explorer.svg" alt="Open the interactive 4D Explorer"></a>
</p>

**COG4D reconstructs moving objects from a single RGB video.** It estimates each object's complete 3D shape, including surfaces hidden from the camera, and tracks how that shape moves through the scene.

<a href="https://yanglei18.github.io/COG4D-project/?demo=spin&amp;view=spatial#demos"><img src="assets/readme/turntable.webp" width="100%" alt="A can, a box and a ball rotate together. The three synchronized views show the RGB input, visible 3D points and completed objects."></a>

<p align="center">
  <a href="https://yanglei18.github.io/COG4D-project/?scene=spin#explorer"><strong>Rotate this scene in 4D</strong></a> &nbsp;·&nbsp;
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

[All demos](https://yanglei18.github.io/COG4D-project/#demos) · [Three-minute overview with English and Chinese captions](https://yanglei18.github.io/COG4D-project/#overview) · [1080p video](https://yanglei18.github.io/COG4D-project/assets/overview.mp4)

## How it works

In [frame 28](https://yanglei18.github.io/COG4D-project/?fit=28#grounding), the gripper hides part of the box. Fitting that frame alone selects match set **B**. With clearer views later in the video, COG4D selects **C** from the same three candidates. This is how the rest of the track helps resolve an ambiguous view.

[![COG4D pipeline from the paper. Scene decomposition and object completion feed the correspondence and trajectory solver.](assets/readme/framework.png)](https://yanglei18.github.io/COG4D-project/#method)

1. **Track each object.** SAM 3 follows the object through the video. Scene pointmaps tell us where its visible pixels lie in 3D.
2. **Recover its shape.** We [select a clear view](multi_object/workers/round3/src/cog4d/decomposition/reference_selection.py) of the object and use SAM 3D to predict its complete geometry.
3. **Fit the shape to the video.** MASt3R matches rendered views of the object to the video frames. Each rendered pixel points back to the 3D model, so we can [pair points on the model with points in the scene](multi_object/workers/round3/src/cog4d/correspondence/lifting.py). The [solver](multi_object/workers/round3/src/cog4d/grounding/optimizer.py) alternates between choosing these matches and refining the object's scale and trajectory.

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

COG4D runs on Linux x86-64 with NVIDIA GPUs, a CUDA 12.x toolkit and
[bubblewrap](docs/environment.md#host-requirements). We reconstructed all
**991 frames across seven sequences in about two hours** on eight RTX 3090s.
Allow [160 GiB of working space](docs/environment.md#storage) in addition to
the models and dataset. Our [completed run](docs/multi-object.md#runtime)
kept **8.7 GiB** of results, including the evaluation.

### Install once

```bash
git clone --depth 1 https://github.com/yanglei18/COG4D.git
cd COG4D
conda create -n cog4d python=3.11 pip -y
conda activate cog4d
bash scripts/install.sh
```

Use **`conda activate cog4d`** whenever you return. The installer keeps the two
GPU dependency sets separate and the launcher selects them automatically.
By default, model sources, weights and evaluation data go in `~/cog4d-run`.
To use another disk, [set `WORK` before installing](docs/environment.md#storage).

### Reconstruct from RGB

Request access to [SAM 3 and SAM 3D Objects](docs/models.md#access-and-setup),
then download the weights. [Extract Multi-Object](docs/data.md#download-multi-object)
and set `SENSOR` to the directory containing `ball/`, `box_spin/` and the other five sequences.

```bash
hf auth login
python scripts/download_models.py
export SENSOR=/path/to/multi_cam_dataset
bash scripts/run_multi_object.sh check outputs/preflight
bash scripts/run_multi_object.sh predict outputs/predictions
```

Open [each sequence's folder](docs/multi-object.md#read-the-results) to find
its object meshes, trajectories, camera poses and background point cloud.
The launcher uses GPUs 0–7 by default. You can [select fewer GPUs](docs/multi-object.md#runtime).

If a run stops, keep the output directory and [resume the same run](docs/multi-object.md#resume-an-interrupted-run).

```bash
bash scripts/run_multi_object.sh predict outputs/predictions --resume
```

### Evaluate on Multi-Object

Scoring uses depth from all four cameras and the [Multi-Object evaluation
data v1.0](docs/data.md#evaluation-data). To score the predictions above, run

```bash
python scripts/download_reference.py
bash scripts/run_multi_object.sh score outputs/predictions
```

To reconstruct and score in one step, run
`bash scripts/run_multi_object.sh evaluate outputs/scored`. This also writes
`outputs/scored/summary.json` for comparison with our [per-sequence results](docs/multi-object.md#evaluation).
The release uses rebuilt reference surfaces, so the scores differ from the paper table above.

The [developer guide](docs/development.md) explains which code runs and how to test changes offline.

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
