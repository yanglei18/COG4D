"""Multi-Object execution profile. Prediction and reference scoring run separately."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import g49_bundle as bundle
from .g49_metrics import summarize

_MODELS = (
    "pi3/model.safetensors",
    "pi3/model_pi3x.safetensors",
    "sam3/sam3.pt",
    "moge2/model.pt",
    "mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
    "dinov2/dinov2_vitl14_reg4_pretrain.pth",
    "dinov2/repo/hubconf.py",
)


def _validate(args: argparse.Namespace) -> None:
    if (args.first_trial or 1) + (args.trials or 1) > 4:
        raise ValueError("G49-A repeat labels must stay in r1 through r3")
    if args.gpus is not None:
        from .g49_parallel import _pairs

        _pairs(args.gpus)
    elif getattr(args, "mast3r_batch_size", None) is not None:
        raise ValueError("--mast3r-batch-size requires --gpus")
    for name in ("backends", "weights", "main_env", "sam3d_env"):
        if not getattr(args, name, None):
            raise ValueError("G49-A requires --" + name.replace("_", "-"))
    for name, value in {
        "start_index": 0,
        "frame_stride": 1,
        "num_frames": None,
        "input_fps": None,
        "config_name": "full_pi3_area",
        "config_dir": None,
        "max_iterations": 32,
        "seed_frame_id": None,
        "threshold": 0.5,
        "materialize": False,
        "sequence_id": "sequence",
        "camera_id": "camera_0",
        "track_token": "object_0",
    }.items():
        if getattr(args, name) != value:
            raise ValueError("G49-A fixes --" + name.replace("_", "-"))
    if not shutil.which("bwrap"):
        raise RuntimeError("G49-A requires Linux with bubblewrap (bwrap)")


def _sandbox(code: Path, paths: dict[str, Path], revision: str) -> list[str]:
    # Only expose OS libraries, model inputs and the new run. No checkout,
    # previous predictions or evaluation references on the worker search path.
    command = [
        "env",
        "-i",
        "PATH=/usr/bin:/bin",
        "bwrap",
        "--die-with-parent",
        "--dev-bind",
        "/dev",
        "/dev",
        "--proc",
        "/proc",
        "--bind",
        "/tmp",
        "/tmp",
    ]
    for system in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/sys"):
        if Path(system).exists():
            command.extend(["--ro-bind", system, system])
    for name in ("main_env", "sam3d_env"):
        prefix = str(paths[name])
        command.extend(["--ro-bind", prefix, prefix])
    command.extend(["--bind", str(code), "/opt/cog4d"])
    for source, destination in (
        (paths["main_env"], "main"),
        (paths["sam3d_env"], "sam3d"),
        (paths["source"], "multi_object"),
        (code.parent / "native", "cog4d/mo90/SAM4D"),
        (paths["backends"] / "mast3r", "cog4d/mo90/mast3r"),
        (paths["weights"] / "sam3d", "backend/data/models/sam3d"),
        (paths["weights"] / "dinov2", "backend/data/models/dinov2"),
    ):
        command.extend(
            ["--ro-bind", str(source.resolve(strict=True)), "/opt/" + destination]
        )
    for model in _MODELS:
        if not model.startswith("dinov2/"):
            checkpoint = (paths["weights"] / model).resolve(strict=True)
            command.extend(
                ["--ro-bind", str(checkpoint), "/opt/backend/data/models/" + model]
            )
    for key, value in {
        "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": "/opt/cog4d",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "COG4D_SAM4D_SOURCE_COMMIT": revision,
        "COG4D_MAST3R_SOURCE_COMMIT": bundle.MAST3R,
    }.items():
        command.extend(["--setenv", key, value])
    return [*command, "--chdir", "/opt/cog4d"]


def _weights(code: Path, folder: Path) -> dict[str, str]:
    files = list(_MODELS)
    for line in (code / "sam3d_config_no_moge.yaml").read_text().splitlines():
        if "_path: /opt/backend/data/models/" in line:
            files.append(line.split("/opt/backend/data/models/", 1)[1].strip())
    for name in files:
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty model file: {path}")
    return {name: bundle.digest(folder / name) for name in sorted(set(files))}


def _write(path: Path, data: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def run(args: argparse.Namespace) -> int:
    _validate(args)
    root = args.output.expanduser().resolve()
    paths = {
        k: getattr(args, k).expanduser().resolve(strict=True)
        for k in ("source", "main_env", "sam3d_env", "backends", "weights", "resources")
        if getattr(args, k)
    }
    for prefix in ("main_env", "sam3d_env"):
        if not os.access(paths[prefix] / "bin/python", os.X_OK):
            raise FileNotFoundError(paths[prefix] / "bin/python")
    code = bundle.extract(root)
    launcher = "predict.sh"
    scheduling = {}
    batch = getattr(args, "mast3r_batch_size", None)
    if args.gpus:
        from .g49_schedule import install

        scheduling = install(code, args.gpus, batch)
        launcher = "parallel_predict.sh"
    revision = bundle.stage_backends(root, paths["backends"])
    sandbox = _sandbox(code, paths, revision)
    python = "/opt/sam3d/bin/python"
    subprocess.run([*sandbox, python, "-B", "build_renderer.py"], check=True)
    subprocess.run(
        [*sandbox, python, "-B", "check.py", "--inputs", "/opt/multi_object"],
        check=True,
    )
    manifest = {
        "profile": "g49-a",
        "commit": bundle.REVISION,
        "archive": bundle.DIGEST,
        "native": revision,
        "mast3r": bundle.MAST3R,
        "seed": 0,
        "paths": {k: str(v) for k, v in paths.items()},
        "renderer": bundle.digest(code / "goal46_20261216/shape/draw.so"),
        "weights": _weights(code, paths["weights"]),
        "trials": 0 if args.check_only else args.trials or 1,
        "first_trial": args.first_trial or 1,
        "gpus": (args.gpus or "0,1").split(","),
        "scheduler": scheduling,
        "resident_mast3r": batch is not None,
        "mast3r_batch_size": batch or 1,
    }
    _write(root / "manifest.json", manifest)
    if args.check_only:
        print("G49-A inputs verified. No predictions or evaluation requested.")
        return 0
    scores: list[Path] = []
    start = args.first_trial or 1
    for index in range(start, start + (args.trials or 1)):
        trial = f"r{index}"
        predictions = code / bundle.DRIVER / trial
        print(f"Starting {trial} from cam1 RGB", flush=True)
        subprocess.run([*sandbox, "bash", launcher, trial], check=True)
        if "resources" in paths:
            subprocess.run(
                [
                    str(paths["sam3d_env"] / "bin/python"),
                    "-B",
                    str(root / "benchmark/evaluate.py"),
                    str(predictions),
                    "--resources",
                    str(paths["resources"]),
                    "--sensor",
                    str(paths["source"]),
                ],
                env={
                    k: v
                    for k, v in os.environ.items()
                    if k not in ("PYTHONPATH", "PYTHONOPTIMIZE")
                },
                check=True,
            )
            scores.append(predictions / "evaluation/scores.json")
            result = summarize(scores, root / "summary.json")
            print(json.dumps(result["mean"]), flush=True)
    return 0
