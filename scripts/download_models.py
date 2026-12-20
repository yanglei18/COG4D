"""Fetch the Multi-Object model weights, or verify a local installation without network access."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


MANIFEST = Path(__file__).resolve().parents[1] / "configs/multi-object/weights.json"
HUB = {
    "pi3/model.safetensors": ("yyfz233/Pi3", "ae722e7039287d0c8fde9f11f197f804f44b510c", "model.safetensors"),
    "pi3/model_pi3x.safetensors": ("yyfz233/Pi3X", "bb1deea4d7423de5b30691739cb451a3f57dc1d5", "model.safetensors"),
    "moge2/model.pt": ("microsoft/moge-2-vitl-normal", "645fabb53d03bef4aba84af20855c47b5dc0fe50", "model.pt"),
    "sam3/sam3.pt": ("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7", "sam3.pt"),
}
for component in ("ss_generator", "ss_decoder", "slat_generator", "slat_decoder_gs",
                  "slat_decoder_gs_4", "slat_decoder_mesh"):
    for suffix in ("ckpt", "yaml"):
        name = f"{component}.{suffix}"
        HUB[f"sam3d/{name}"] = ("facebook/sam-3d-objects",
                               "2e73555018d2741ccd486e56c24fac41155a1dc6",
                               f"checkpoints/{name}")

DIRECT = {
    "dinov2/dinov2_vitl14_reg4_pretrain.pth":
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
    "mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth":
        "https://download.europe.naverlabs.com/ComputerVision/MASt3R/"
        "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
}
SOURCE = "dinov2/repo/hubconf.py"


def verify(path, digest):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError("SHA-256 mismatch")


def fetch(key, dest, digest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if key in DIRECT:
        part = dest.with_name(f".{dest.name}.part")
        if part.is_symlink():
            raise ValueError("unexpected symlink")
        if part.exists() and part.stat().st_size:
            try:
                verify(part, digest)
            except ValueError:
                pass
            else:
                os.link(part, dest)
                part.unlink()
                return
        subprocess.run(["curl", "-q", "--proto", "=https", "--fail", "--location",
                        "--continue-at", "-", "--output", str(part), DIRECT[key]], check=True)
        verify(part, digest)
        os.link(part, dest)
        part.unlink()
    else:
        from huggingface_hub import hf_hub_download

        repo, revision, filename = HUB[key]
        cached = hf_hub_download(repo, filename, revision=revision,
                                 endpoint="https://huggingface.co", token=repo.startswith("facebook/"))
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            staged = Path(work) / dest.name
            shutil.copyfile(cached, staged)
            verify(staged, digest)
            os.link(staged, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    work = Path(os.environ.get("WORK") or Path.home() / "cog4d-run")
    parser.add_argument("--weights", type=Path,
                        default=os.environ.get("WEIGHTS") or work / "weights",
                        help="Model directory (default: WEIGHTS or WORK/weights)")
    parser.add_argument("--check-only", action="store_true", help="Read local files only")
    args = parser.parse_args()
    pins = json.loads(MANIFEST.read_text())
    if pins.keys() != HUB.keys() | DIRECT.keys() | {SOURCE}:
        parser.error("unexpected file list in weights.json")
    if not args.check_only:
        os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        os.environ["HF_DEBUG"] = "0"
    failures = 0
    for key, digest in sorted(pins.items()):
        dest = args.weights.expanduser() / key
        try:
            if dest.exists() or dest.is_symlink():
                verify(dest, digest)
            elif args.check_only or key == SOURCE:
                raise FileNotFoundError
            else:
                print("FETCH", key, flush=True)
                fetch(key, dest, digest)
        except Exception as exc:
            # Hub exceptions may include signed download URLs.
            reason = "SHA-256 mismatch" if str(exc) == "SHA-256 mismatch" else type(exc).__name__
            print("FAIL", key, reason, flush=True)
            failures += 1
        else:
            print("OK", key, flush=True)
    print(f"{len(pins) - failures}/{len(pins)} verified")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
