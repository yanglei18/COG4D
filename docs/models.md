# Model weights for Multi-Object

After [installation](environment.md), activate `cog4d` and run the commands
below from the repository root. Allow about 31 GB for model files and 27 GB
for the Hugging Face cache. The installer prepares the DINOv2 source tree.
The downloader places the weights beside it in `~/cog4d-run/weights` unless
you [choose another disk](environment.md#storage).

## Access and setup

1. Request access to [SAM 3](https://huggingface.co/facebook/sam3)
   and [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects).
   Meta reviews each request separately.
2. After both are approved, use a [read token](https://huggingface.co/settings/tokens)
   from the approved account. Enter it at the interactive prompt. You can
   decline storage in Git credentials.

```bash
conda activate cog4d
hf auth login
python scripts/download_models.py
python scripts/download_models.py --check-only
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

| Model and code | Official file | Path under the weights directory |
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
