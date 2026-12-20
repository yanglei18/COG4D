"""Immutable evaluator-only dense reference observations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from cog4d.io import safe_artifact_path
from cog4d.io.artifacts import sha256_file


def _check(path: Path, digest: str) -> None:
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f"support binding missing or changed: {path}")


def geometry_bindings(manifest: dict) -> list[dict]:
    """Bind actual static and object geometry, without reading predictions."""
    result = []
    for sequence in manifest["sequences"]:
        artifacts = [sequence["static_anchor"]]
        artifacts.extend(
            observation["point_cloud"]
            for obj in sequence["objects"]
            for observation in obj["observations"]
        )
        result.extend({"path": a["path"], "sha256": a["sha256"]} for a in artifacts)
    return result


def load_support(path: Path) -> dict[str, Any]:
    """Validate all sidecar bytes and current GT bindings before use."""
    path = Path(path).resolve()
    if path.is_dir():
        path /= "support_manifest.json"
    support = json.loads(path.read_text())
    if support.get("schema_version") != "cog4d_gt_support_v1":
        raise ValueError("unsupported support schema")
    reference = safe_artifact_path(path.parent, support["reference_root"])
    _check(reference / "gt_manifest.json", support["gt_manifest_sha256"])
    _check(reference / "provenance.json", support["provenance_sha256"])
    gt = json.loads((reference / "gt_manifest.json").read_text())
    if geometry_bindings(gt) != support["geometry_bindings"]:
        raise ValueError("support geometry bindings do not match GT")
    for artifact in support["geometry_bindings"]:
        _check(safe_artifact_path(reference, artifact["path"]), artifact["sha256"])
    if support.get("bundle_lock_sha256"):
        _check(reference / "bundle_lock.json", support["bundle_lock_sha256"])
    identities = set()
    for view in support["views"]:
        identity = (view["frame_index"], view["camera_id"])
        if identity in identities:
            raise ValueError("duplicate support view")
        identities.add(identity)
        _check(safe_artifact_path(path.parent, view["path"]), view["sha256"])
    support["_root"] = path.parent
    support["_reference_root"] = reference
    return support


def load_views(support: dict[str, Any], frame_index: int) -> list[dict[str, Any]]:
    """Read dense arrays, preserving invalid rays separately from missing depth."""
    result = []
    for view in support["views"]:
        if view["frame_index"] != frame_index:
            continue
        path = safe_artifact_path(support["_root"], view["path"])
        _check(path, view["sha256"])
        with np.load(path, allow_pickle=False) as arrays:
            item = dict(view, **{key: arrays[key] for key in arrays.files})
        shape = item["depth_m"].shape
        if len(shape) != 2 or item["rays"].shape != (*shape, 3):
            raise ValueError("invalid dense support shape")
        for key in ("ray_valid", "valid", "labels", "support_labels"):
            if item[key].shape != shape:
                raise ValueError(f"invalid support {key} shape")
        if item["camera_to_anchor"].shape != (4, 4):
            raise ValueError("invalid support calibration")
        if np.any(item["valid"] & ~item["ray_valid"]):
            raise ValueError("reliable depth requires valid ray")
        result.append(item)
    if not result:
        raise ValueError(f"no support for frame {frame_index}")
    return sorted(result, key=lambda view: view["camera_id"])
