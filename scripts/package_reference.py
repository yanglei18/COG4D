"""Maintainer export from the original G49-A resources, excluding sensor data.

Run with --resources ROOT --output NEW_DIR. Use download_reference.py to
install the public data instead. This export needs the full camera archives.
Requires NumPy. Only poses and scale are retained from camera records.
The frozen clouds use constant gray (180, 180, 180) at every vertex.
"""

import argparse
import ast
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

from check_reference import GT, MASKS, REPLAY, ROOT
from download_reference import MANIFEST, PIN, VERSION

# SHA-256 of sorted "relative_path sha256\n" lines for unpinned metadata.
REPLAY_PIN = "661367c0bf4f95180b9f9a83f8a1c4fe08c50ca944db69cba8ac0c948f687fec"
SCALE_PIN = "2cee55b4dc07a3de49662e33dbe2152df242bcc5dcca97913d2e36fe65c16a67"
SHAPES = {
    "xyz.npy": (4, 378, 672, 3),
    "conf.npy": (4, 378, 672),
    "poses.npy": (4, 4, 4),
    "world.npy": (4, 378, 672, 3),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(root, name, expected=None):
    path = root
    for component in name.split("/"):
        require(re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", component), "Unsafe path")
        path /= component
        require(not path.is_symlink(), "Unexpected symbolic link")
    require(path.is_file(), "Missing resource")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None:
        require(digest == expected, "Resource SHA-256 mismatch")
    return data, digest


def check_json(data):
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str):
            require(not re.search(
                r"(^|[\s=])[/~]|\\|@|://|\.\./|token|password|secret|credential|"
                r"private.key|api.key|authorization|bearer |github_pat_|ghp_|sk-",
                value, re.I), "Unexpected path or sensitive field in metadata")

    result = json.loads(data)
    visit(result)
    return result


def check_npz(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        require(not archive.comment and archive.namelist() == list(SHAPES), "Unexpected NPZ members")
        for entry in archive.infolist():
            shape = SHAPES[entry.filename]
            require(not entry.comment and not entry.extra and entry.compress_type == zipfile.ZIP_STORED
                    and entry.file_size == 128 + 4 * math.prod(shape), "Unexpected NPZ layout")
            with archive.open(entry) as stream:
                header = stream.read(128)
            require(header[:10] == b"\x93NUMPY\x01\x00v\x00" and
                    ast.literal_eval(header[10:].decode("ascii").strip()) ==
                    {"descr": "<f4", "fortran_order": False, "shape": shape}, "Unexpected NPY header")


def check_group(group, count, pin):
    lines = "".join(f"{name} {group[name]}\n" for name in sorted(group))
    require(len(group) == count and hashlib.sha256(lines.encode()).hexdigest() == pin,
            "Frozen metadata mismatch")


def compact_camera(data, frame, scale):
    import numpy as np

    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        poses = archive["poses"]
    transform = np.asarray(frame["poses"]) @ poses
    transform[:, :3, 3] *= scale
    require(np.isfinite(transform).all() and np.max(abs(transform[1] - np.eye(4))) < 1e-4,
            "Invalid camera transform")
    output = io.BytesIO()
    np.savez(output, poses=poses)
    return output.getvalue()


def inventory(root, pins, generated):
    files = {}

    def add(name, expected=None):
        require(name not in files, "Duplicate resource")
        data, digest = read(root, name, expected)
        files[name] = dict(size=len(data), sha256=digest)
        if name.endswith(".json"):
            return check_json(data)

    def replace(name, value):
        data = value if isinstance(value, bytes) else json.dumps(
            value, separators=(",", ":"), allow_nan=False).encode()
        generated[name] = data
        digest = hashlib.sha256(data).hexdigest()
        files[name] = dict(size=len(data), sha256=digest)
        return digest

    def catalog(name):
        return add(name, pins["files"][name])

    gt = add(f"{GT}/gt_manifest.json", pins["reference_sha256"])
    catalog("goal49_20261216/rig/rig.json")
    layout = catalog("goal49_20261216/reference/hybrid.json")
    masks = catalog(f"{MASKS}/index.json")
    views = {(r["scene"], r["frame"], r["oid"]): r["views"] for r in masks["observations"]}
    for scene in gt["sequences"]:
        refs = [scene["static_anchor"]]
        refs.extend(obs["point_cloud"] for obj in scene["objects"] for obs in obj["observations"])
        for ref in refs:
            require(ref["path"].endswith(".ply"), "Unexpected cloud format")
            add(f"{GT}/{ref['path']}", ref["sha256"])
    require(len(files) == 1950, "Expected four catalogs and 1946 clouds")

    replay, meta, scales = {}, {}, {}
    for s in sorted({row["s"] for row in layout["rows"]}):
        name = f"{REPLAY}/replay/{s}.json"
        replay[s] = add(name)["frames"]
        meta[name] = files[name]["sha256"]
    check_group(meta, 7, REPLAY_PIN)

    cameras = {}
    for row in layout["rows"]:
        s, i = row["s"], row["i"]
        frame = replay[s][i]
        require(frame["i"] == i and frame["source"], "Invalid replay")
        stem = f"{REPLAY}/run{6 + row['j'] % 4}/{s}/{i:05d}"
        name = stem + ".json"
        scale = add(name)
        require(scale["scene"] == s and scale["i"] == i and
                0 < scale["scale01"] < math.inf, "Invalid scale")
        scales[name] = files[name]["sha256"]
        replace(name, {"scale01": scale["scale01"]})
        cameras[stem + ".npz"] = (frame, scale["scale01"])
        if len(row["oid"]) > 1:
            for oid in row["oid"]:
                selection = views[s, i, oid]
                require(len(selection) == 4, "Incomplete mask views")
                for cam in selection:
                    if cam["pixels"]:
                        require(cam["path"].endswith(".png"), "Unexpected mask format")
                        add(f"{MASKS}/{cam['path']}", cam["sha256"])
    check_group(scales, 991, SCALE_PIN)
    require(len(files) == 1950 + 7 + 991 + 6234, "Incomplete masks")
    require(len(cameras) == sum(map(len, replay.values())) == 991, "Incomplete camera set")
    for name, (frame, scale) in cameras.items():
        data, _ = read(root, name, frame["source"])
        check_npz(data)
        frame["source"] = replace(name, compact_camera(data, frame, scale))
    for scene, frames in replay.items():
        replace(f"{REPLAY}/replay/{scene}.json", {
            "frames": [{key: frame[key] for key in ("i", "poses", "source")} for frame in frames]
        })
    return files


def manifest(files):
    return (json.dumps({"version": VERSION, "files": files}, indent=2, sort_keys=True) + "\n").encode()


def package(root, output, files, generated):
    data = manifest(files)
    require(hashlib.sha256(data).hexdigest() == PIN, "Export differs from published manifest")
    output.mkdir(parents=True, exist_ok=False)
    for name, item in files.items():
        value = generated.get(name)
        if value is None:
            value, _ = read(root, name, item["sha256"])
        require(hashlib.sha256(value).hexdigest() == item["sha256"], "Changed data")
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(value)
    (output / MANIFEST).write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.resources.resolve()
    pins = json.loads((ROOT / "multi_object/goal50_20261216/frozen.json").read_bytes())
    generated = {}
    files = inventory(root, pins, generated)
    package(root, args.output, files, generated)
    print(f"{len(files)} verified files and {MANIFEST} exported. Include the data tag README separately.")


if __name__ == "__main__":
    main()
