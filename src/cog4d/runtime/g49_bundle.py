"""Stage the published Multi-Object code unchanged, beside a native worker bridge."""

import gzip
import hashlib
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

REVISION = "89d51a7b16ac929b5d3ce5004391e9da972e476f"
ARCHIVE = Path(__file__).with_name("g49-a.tar.gz")
# Hash the Git tar stream, independent of the host's zlib compression version.
DIGEST = "bdd060bbe0afaafa1500e88de0cdbdd62cfd3c9df2d2eb3ee3081b39055d2433"
MAST3R = "f5209afc300cec36239a7ac992263f36847bbba0"
DRIVER = "goal50_20261216"
SOURCES = (
    "Pi3/pi3/models/pi3x.py",
    "MoGe/moge/model/v2.py",
    "sam3/sam3/model_builder.py",
    "sam-3d-objects/notebook/inference.py",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(root: Path) -> Path:
    """Only unpack the pinned archive into a new, private workspace."""
    with gzip.open(ARCHIVE, "rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != DIGEST:
            raise ValueError("G49-A source archive checksum mismatch")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for item in tar:
            if (
                not (item.isfile() or item.isdir())
                or ".." in Path(item.name).parts
                or not (
                    item.name.startswith(("multi_object/", "benchmark/"))
                    or item.name in ("multi_object", "benchmark")
                )
            ):
                raise ValueError(f"Invalid archive entry: {item.name}")
            tar.extract(item, root, filter="data")
    return root / "multi_object"


# Only the sealed worker wheels use these module names. Keep their ABI outside
# the installed package so that the legacy name can never affect a normal run.
_EXPORTS = {
    "pi3x/inputs": "pi3 import prepare_pi3x_inputs",
    "pi3x/model": "pi3 import load_pi3x_model, run_pi3x_inference",
    "pi3x/runner": "pi3 import (load_pi3x_model, prepare_pi3x_inputs, "
    "resize_pi3x_conf, resize_pi3x_frame, run_pi3x_inference, run_pi3x_long_sequence)",
    "geometry/processing": "pi3 import compute_target_size, resize_pointmap\n"
    "from cog4d_native.sam3d import to_pytorch3d_coords",
    "sam3/tracker": "sam3 import run_sam3_tracking_native",
    "compat": "sam3d import install_kaolin_stub",
    "sam3d/utils": "sam3d import sam3d_rotation_to_matrix",
    "mesh/colors": "sam3d import extract_glb_mesh, select_sam3d_vertices_faces_colors",
    "pipeline/mesh_quality": "sam3d import ensure_export_mesh_colors",
    "alignment/mast3r/matcher": "mast3r import _prepare_mast3r_matcher, "
    "_run_mast3r_matches",
    "alignment/mast3r/solver_primitives": "mast3r import _run_mast3r_matches",
}


def bridge(target: Path) -> None:
    adapters = Path(__file__).parents[1] / "adapters"
    native = target / "cog4d_native"
    native.mkdir(parents=True)
    for name in ("__init__", "sam3", "sam3d", "pi3", "mast3r"):
        shutil.copyfile(adapters / f"{name}.py", native / f"{name}.py")
    package = target / "sam4d_pipeline"
    for module, symbols in _EXPORTS.items():
        file = package / f"{module}.py"
        file.parent.mkdir(parents=True, exist_ok=True)
        parent = file.parent
        while parent != target:
            (parent / "__init__.py").touch()
            parent = parent.parent
        file.write_text(f"from cog4d_native.{symbols}\n")


def git(folder: Path, *args: str) -> str:
    # The snapshot has its own Git metadata. Never consult the user's project
    # index, hooks, signing configuration or identity.
    env = {
        "PATH": os.environ["PATH"],
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z",
        "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z",
    }
    return subprocess.check_output(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "user.name=COG4D",
            "-c",
            "user.email=snapshot@localhost",
            *args,
        ],
        cwd=folder,
        env=env,
        text=True,
    ).strip()


def _stage_dino(native: Path) -> None:
    """Avoid Torch Hub's per-worker file:// checkpoint copy in the private tree."""
    path = native / "sam-3d-objects/sam3d_objects/model/backbone/dit/embedder/dino.py"
    if path.resolve(strict=True) != native.resolve() / path.relative_to(native):
        raise ValueError("Refusing to modify a linked DINO backend")
    source = path.read_text()
    original = """                self.backbone = torch.hub.load(
                    repo_or_dir=str(repo_path),
                    model=dino_model,
                    source="local",
                    verbose=False,
                    weights=str(weights_path),
                    **backbone_kwargs,
                )
"""
    if source.count("            try:\n" + original) != 1:
        raise ValueError("Expected exactly one patched Multi-Object DINO loader")
    # Prepopulate the exact cache entry used by load_state_dict_from_url.
    # Leave the hub entry point and its deserialization policy untouched.
    cache = """                if backbone_kwargs.get("pretrained", True):
                    checkpoint = weights_path.resolve(strict=True)
                    cached = Path(torch.hub.get_dir()) / "checkpoints" / checkpoint.name
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        cached.symlink_to(checkpoint)
                    except FileExistsError:
                        if not cached.samefile(checkpoint):
                            raise RuntimeError(f"Conflicting DINO cache entry: {cached}")
"""
    path.write_text(source.replace(original, cache + original))


def stage_backends(root: Path, sources: Path) -> str:
    """Record the actual adapters and external code as a clean source tree."""
    for source in (*SOURCES, "mast3r/dust3r/dust3r/model.py"):
        if not (sources / source).is_file():
            raise FileNotFoundError(sources / source)
    matcher = sources / "mast3r"
    if git(matcher, "rev-parse", "HEAD") != MAST3R or git(
        matcher, "status", "--porcelain"
    ):
        raise ValueError(f"Expected clean MASt3R checkout {MAST3R} including DUSt3R")
    native = root / "native"
    bridge(native)
    for source in SOURCES:
        name = source.split("/")[0]
        shutil.copytree(
            sources / name,
            native / name,
            symlinks=True,
            ignore=shutil.ignore_patterns(
                ".git",
                "__pycache__",
                "*.pyc",
                "pretrained_model",
                "*.pth",
                "*.safetensors",
                "*.ckpt",
            ),
        )
    _stage_dino(native)
    git(native, "init", "-q")
    git(native, "add", "-f", ".")
    git(native, "commit", "-qm", "COG4D runtime snapshot")
    return git(native, "rev-parse", "HEAD")
