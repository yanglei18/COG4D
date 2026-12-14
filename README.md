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

The project page includes selected Pi3X demonstrations with additional pose refinement. The benchmark scores come from the paper's π³ experiments. The examples include an author-provided checkout video, EgoTouch, EgoLoc, Humanoid everyday and Multi-Object sequences.

## Code

This repository is reserved for the COG4D reconstruction code. The [project website](https://github.com/yanglei18/COG4D-project) is maintained separately.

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
