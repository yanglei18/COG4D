# License scope and acknowledgments

The [MIT license](LICENSE) covers the original COG4D software and its
documentation. Keep the copyright and permission notice when redistributing
the software or substantial portions of it. This includes our adapters and
the COG4D code in the archived Multi-Object workers.

Third-party code, patches to third-party sources, model files, datasets,
Multi-Object evaluation data and demonstration media retain their respective terms. The
MIT license for COG4D grants no additional rights to these materials.
In particular, some dependencies of the Multi-Object pipeline restrict
commercial use. Check the terms for every component used in your application.

## Patches included in this repository

Each patch targets the revision recorded in [backends.json](configs/multi-object/backends.json).
The patches only apply to the separate backend checkouts. The corresponding
upstream license is included with each patch.

| Component | Changes for Multi-Object | Terms |
| --- | --- | --- |
| Microsoft MoGe | [Compatibility with the installed utils3d API](patches/MoGe/multi-object.patch) | [MoGe license and notices](patches/MoGe/LICENSE) |
| SAM 3, Meta Platforms, Inc. and affiliates | [Predictor, input and model-loading compatibility](patches/sam3/multi-object.patch) | [SAM License](patches/sam3/LICENSE) |
| SAM 3D Objects, Meta Platforms, Inc. and affiliates | [Local DINOv2 loading, pointmap input and inference dependencies](patches/sam-3d-objects/multi-object.patch) | [SAM License](patches/sam-3d-objects/LICENSE) |

## Separately obtained dependencies

* [Pi3 and Pi3X](https://github.com/yyfz/Pi3/blob/85a66ebffb4b70854c0fb0698b1f494d3d41fd77/LICENSE) have non-commercial terms.
* [MASt3R](https://github.com/naver/mast3r/blob/f5209afc300cec36239a7ac992263f36847bbba0/LICENSE) and [DUSt3R](https://github.com/naver/dust3r/blob/3cc8c88c413bb9e34c41db0e0eef99c2ee010b12/LICENSE) have CC BY-NC-SA 4.0 terms. See the [MASt3R checkpoint documentation](https://github.com/naver/mast3r#checkpoints) for additional conditions.
* [CroCo](https://github.com/naver/croco/blob/d7de0705845239092414480bd829228723bf20de/LICENSE) also uses CC BY-NC-SA 4.0. See [DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8), [MoGe](https://github.com/microsoft/MoGe), [SAM 3](https://github.com/facebookresearch/sam3) and [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) for their terms.
* Obtain checkpoints from the [model providers](docs/models.md), including separate access approvals for the two SAM models. Download Multi-Object from [4DPM](https://github.com/makezur/4D_PM#data) and the [evaluation data](docs/data.md#evaluation-data) separately.

We thank the authors of these projects and the dataset creators. The
standalone runner carries forward the authors' earlier SAM4D work with
COG4D adapters and import aliases. No local SAM4D checkout is required.
