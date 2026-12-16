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
  <a href="https://yanglei18.github.io/COG4D-project/#overview"><img src="assets/readme/video.svg" alt="Watch the three-minute overview"></a>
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

[Browse all demos](https://yanglei18.github.io/COG4D-project/#demos) · [Watch the narrated overview](https://yanglei18.github.io/COG4D-project/#overview)

## How it works

When a box turns edge-on, the camera sees only a narrow strip. Several poses may explain that strip. COG4D uses the **same shape and scale across the track**, so clearer views help decide which matches to trust in a partially occluded frame.

[![COG4D pipeline from the paper. Scene decomposition and object completion feed the correspondence and trajectory solver.](assets/readme/framework.png)](https://yanglei18.github.io/COG4D-project/#method)

1. **Separate objects from the scene.** SAM 3 tracks object masks. Scene pointmaps give the visible pixels a 3D position.
2. **Complete each object.** SAM 3D uses a [reference frame](multi_object/round3/src/cog4d/decomposition/reference_selection.py) to predict a complete shape in the object's own coordinate system.
3. **Ground the shape over time.** MASt3R matches the observed object to rendered views of its shape. [Render indices and pointmaps](multi_object/round3/src/cog4d/correspondence/lifting.py) turn these matches into 3D point pairs. The [track-level solver](multi_object/round3/src/cog4d/grounding/optimizer.py) alternates between selecting correspondences and refining a shared scale and the pose at each supported frame.

[Compare frame-wise and track-level fits](https://yanglei18.github.io/COG4D-project/#grounding) · [Inspect the candidate matches for frame 28](https://yanglei18.github.io/COG4D-project/?fit=28#grounding)

## Quick start

This repository includes the **Multi-Object** reconstruction pipeline, its seven sequence configurations and two complete sets of measurements. The [project gallery](https://yanglei18.github.io/COG4D-project/#demos) also shows other datasets and selected examples with additional pose refinement.

### Explore the saved runs on CPU

With Python 3.9 or later, you can inspect the two recorded runs without downloading models or data.

```bash
git clone https://github.com/yanglei18/COG4D.git
cd COG4D
python3 benchmark/report.py
python3 benchmark/report.py --all-groups > multi_object_scores.csv
```

The [evaluation guide](benchmark/README.md) explains the per-object and per-sequence results, the rebuilt reference A and the two alignment settings. Scoring new predictions requires separate reference assets.

### Reconstruct Multi-Object from RGB

Follow the [setup guide](multi_object/README.md#prepare-a-linux-environment-for-inference) to prepare Linux, two NVIDIA GPUs, the two Python environments, model checkpoints and original RGB frames. Mount the repository's `multi_object/` directory at `/opt/cog4d` with write access.

```bash
cd /opt/cog4d
/opt/sam3d/bin/python build_renderer.py
bash predict.sh r1
```

The [launcher](multi_object/predict.sh) checks the inputs and runs all seven sequences. The output manifest is `goal50_20261216/r1/fixed_R.json`. Keep it with the meshes and depth files in the same trial directory.

<details>
<summary><strong>Implementation details and scope</strong></summary>

The paper uses π³ pointmaps. The released G49-A configuration combines Pi3X, π³ and MoGe estimates and retains the prompts, reference frames and recovery settings used for Multi-Object. See the [stage map](multi_object/README.md#where-to-start) and [execution order](multi_object/goal50_20261216/run_after.sh).

The two recorded runs used the original Linux environment. We verified the packaged code and manifests on CPU. End-to-end GPU inference with the repackaged paths and device indices remains untested.

</details>

## Acknowledgments

COG4D builds on SAM4D, π³, Pi3X, MoGe, SAM 3, SAM 3D Objects and MASt3R. We thank their authors and the dataset creators. The [setup guide](multi_object/README.md) lists the external backends and model files.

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
