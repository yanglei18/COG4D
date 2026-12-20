# Model weights for Multi-Object

Run from the project root. Use an absolute path for `WEIGHTS` and keep it
outside the checkout. Allow about 31 GB for model files plus 27 GB for
the Hugging Face cache. The source trees and environments need additional space.
Each provider's terms apply to its files.

## Access and setup

1. Sign in to Hugging Face in a browser. Open [SAM 3](https://huggingface.co/facebook/sam3)
   and [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects)
   separately. Read the terms, complete each access form and submit both
   requests. Wait for approval on **both** pages before downloading.
2. Use a [read token](https://huggingface.co/settings/tokens) from the approved
   account with permission to read both gated repositories. In a download
   environment, install the Hub client and enter the token at the interactive
   prompt. Decline storage in Git credentials. Keep tokens out of commands,
   logs and project files. See [Hub access instructions](https://huggingface.co/docs/hub/models-gated#access-gated-models).
3. Complete [source setup](environment.md#2-prepare-the-model-source-trees) so the full [DINOv2 source](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)
   is checked out under `$WEIGHTS/dinov2/repo`. The helper checks only
   `hubconf.py` there. Torch Hub also imports the rest of the package.

```bash
echo "${WEIGHTS:?Use the same WEIGHTS directory as in the environment guide}"
python -m pip install 'huggingface_hub>=1.0,<2'
hf auth login
python scripts/download_models.py --weights "$WEIGHTS"
python scripts/download_models.py --weights "$WEIGHTS" --check-only
```

The download requires `curl` and a filesystem supporting hard links. Run one
downloader at a time per directory. Rerun the same command after interruption.
It reuses the Hub cache and resumes direct transfers from hidden `.part`
files. Existing destinations are checked and left untouched. For a mismatch,
preserve the file for inspection and use a fresh destination or move the
affected file aside before retrying. If cached bytes are damaged, retry with
a fresh `HF_HUB_CACHE`. For access errors, check the active account with
`hf auth whoami` and verify both approvals.

The offline command uses only the Python standard library. It exits with
status 0 for **19/19** matches against [weights.json](../configs/multi-object/weights.json).
This verifies the listed bytes only. It does not test model loading or GPU inference.

## Manual download map

The links identify the upstream snapshots used by the downloader. For manual
installation, save the original bytes at the paths below and run the offline
check. Pi3 and Pi3X publish different files with the same upstream name.

| Model and code | Official file | Path under `$WEIGHTS` |
| --- | --- | --- |
| [Pi3](https://github.com/yyfz/Pi3) | [model.safetensors](https://huggingface.co/yyfz233/Pi3/blob/ae722e7039287d0c8fde9f11f197f804f44b510c/model.safetensors) | `pi3/model.safetensors` |
| [Pi3X](https://github.com/yyfz/Pi3) | [model.safetensors](https://huggingface.co/yyfz233/Pi3X/blob/bb1deea4d7423de5b30691739cb451a3f57dc1d5/model.safetensors) | `pi3/model_pi3x.safetensors` |
| [MoGe-2 ViT-L Normal](https://github.com/microsoft/MoGe) | [model.pt](https://huggingface.co/microsoft/moge-2-vitl-normal/blob/645fabb53d03bef4aba84af20855c47b5dc0fe50/model.pt) | `moge2/model.pt` |
| [SAM 3](https://github.com/facebookresearch/sam3) | [sam3.pt](https://huggingface.co/facebook/sam3/blob/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt) | `sam3/sam3.pt` |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) | [checkpoints/](https://huggingface.co/facebook/sam-3d-objects/tree/2e73555018d2741ccd486e56c24fac41155a1dc6/checkpoints) | `sam3d/` directly, 12 files listed below |
| [DINOv2 ViT-L/14 with registers](https://github.com/facebookresearch/dinov2) | [backbone](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth) | `dinov2/dinov2_vitl14_reg4_pretrain.pth` |
| [MASt3R](https://github.com/naver/mast3r) | [metric checkpoint](https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth) | `mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth` |

For SAM 3D Objects, copy both `.yaml` and `.ckpt` for each stem
`ss_generator`, `ss_decoder`, `slat_generator`, `slat_decoder_gs`,
`slat_decoder_gs_4` and `slat_decoder_mesh`. Preserve the YAML bytes.
The mesh decoder uses the `.ckpt` variant.
