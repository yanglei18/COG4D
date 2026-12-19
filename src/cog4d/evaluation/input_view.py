"""Per-frame input-camera diagnostic. Never refit or edit a reference surface."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from cog4d.contracts import EvaluationProtocol, SurfaceMetrics
from cog4d.evaluation.geometry import nearest_neighbor, surface_metrics
from cog4d.io.artifacts import safe_artifact_path

OCCLUSION_MARGIN_M = 0.01
Points = NDArray[np.float64]


@dataclass(frozen=True)
class Camera:
    """Pinhole projection in the reference's cam1 coordinate system."""

    frame_index: int
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    path: Path
    sha256: str

    def depth(self) -> NDArray[np.float64]:
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError(f"Depth digest mismatch: {self.path}")
        with Image.open(io.BytesIO(raw)) as im:
            if (
                im.format != "PNG"
                or im.mode not in {"I", "I;16", "I;16B"}
                or im.size != (self.width, self.height)
            ):
                raise ValueError("Expected a matching single-channel 16-bit PNG")
            z = np.asarray(im, dtype=np.float64)
        return np.where((z > 0) & (z < 65535), z / 1000.0, np.nan)


def load_cameras(path: Path) -> dict[tuple[str, str], Camera]:
    data = json.loads(path.read_bytes())
    if data["schema"] != "cog4d_cam1_depth_v1" or data["unit"] != "mm":
        raise ValueError("Expected cam1 depth in millimeters")
    width, height = data["width"], data["height"]
    if any(type(d) is not int or d < 1 for d in (width, height)):
        raise ValueError("Invalid depth size")
    frames = {}
    seen = set()
    for frame in data["frames"]:
        sid, fid, idx = frame["sequence_id"], frame["frame_id"], frame["frame_index"]
        if not sid or not fid or type(idx) is not int or idx < 0:
            raise ValueError("Invalid camera identity")
        if (sid, fid) in frames or (sid, idx) in seen:
            raise ValueError("Duplicate camera frame")
        seen.add((sid, idx))
        fx, fy, cx, cy = (float(frame[k]) for k in ("fx", "fy", "cx", "cy"))
        if min(fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
            raise ValueError("Invalid camera intrinsics")
        frames[sid, fid] = Camera(
            idx,
            fx,
            fy,
            cx,
            cy,
            width,
            height,
            safe_artifact_path(path.parent, frame["path"]),
            frame["sha256"],
        )
    if not frames:
        raise ValueError("No depth frames")
    return frames


def _project(points: Points, camera: Camera) -> tuple[NDArray[np.int64], Points]:
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite points with shape [N,3]")
    p = points[points[:, 2] > 0]
    u = np.floor(camera.fx * p[:, 0] / p[:, 2] + camera.cx + 0.5)
    v = np.floor(camera.fy * p[:, 1] / p[:, 2] + camera.cy + 0.5)
    inside = (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    p = p[inside]
    pixel = (v[inside] * camera.width + u[inside]).astype(np.int64)
    return pixel, p


def _first_hits(
    pixel: NDArray[np.int64], p: Points
) -> tuple[NDArray[np.int64], Points]:
    """One sample per camera pixel, closest positive Z, XYZ tie break."""
    if not len(p):
        return pixel, p
    order = np.lexsort((p[:, 1], p[:, 0], p[:, 2], pixel))
    first = order[np.r_[True, np.diff(pixel[order]) != 0]]
    return pixel[first], p[first]


def _front(points: Points, camera: Camera) -> tuple[NDArray[np.int64], Points]:
    return _first_hits(*_project(points, camera))


def score_frame(
    camera: Camera,
    reference: Points,
    oa_points: Points | None,
    sg_points: Points | None,
    protocol: EvaluationProtocol,
) -> dict[str, Any]:
    """Compare fixed OA/SG surfaces with independently visible reference points."""
    return _score_frame(camera, reference, oa_points, sg_points, protocol, False)


def score_depth_supported_frame(
    camera: Camera,
    reference: Points,
    oa_points: Points | None,
    sg_points: Points | None,
    protocol: EvaluationProtocol,
    *,
    visible_region: bool = False,
) -> dict[str, Any]:
    """Filter reference samples by measured depth before taking first hits.

    Recovered pixels had an unsupported foreground hit hiding a supported
    reference sample. Predictions always use their original first hits.
    With visible_region, both surfaces are restricted to the supported
    reference rays. A wrong prediction depth never removes a reference ray.
    """
    return _score_frame(
        camera, reference, oa_points, sg_points, protocol, True, visible_region
    )


def _score_frame(
    camera: Camera,
    reference: Points,
    oa_points: Points | None,
    sg_points: Points | None,
    protocol: EvaluationProtocol,
    depth_supported: bool,
    visible_region: bool = False,
) -> dict[str, Any]:
    if (oa_points is None) != (sg_points is None):
        raise ValueError("OA and SG must refer to the same prediction")
    depth = camera.depth().ravel()
    projected, samples = _project(reference, camera)
    pixel, front = _first_hits(projected, samples)
    measured = depth[pixel]
    keep = front[:, 2] <= measured + OCCLUSION_MARGIN_M
    gt = front[keep]
    # A reference in front of the measured scene passed the occlusion test
    # even if its depth disagrees. Preserve v1 and measure this gap separately.
    supported = gt[:, 2] >= measured[keep] - OCCLUSION_MARGIN_M
    n_supported = int(supported.sum())
    counts = {
        "unknown": int(np.isnan(measured).sum()),
        "behind": int((front[:, 2] > measured + OCCLUSION_MARGIN_M).sum()),
        "ahead": len(gt) - n_supported,
        "consistent": n_supported,
    }
    reference_pixels = pixel[keep]
    recovery = {}
    if depth_supported:
        scene = depth[projected]
        valid = (samples[:, 2] >= scene - OCCLUSION_MARGIN_M) & (
            samples[:, 2] <= scene + OCCLUSION_MARGIN_M
        )
        reference_pixels, gt = _first_hits(projected[valid], samples[valid])
        recovered = len(gt) - n_supported
        recovery = dict(
            previous_visible_count=int(keep.sum()),
            previous_consistent_count=n_supported,
            recovered_count=recovered,
        )
        counts["ahead"] -= recovered
        counts["consistent"] = n_supported = len(gt)
    # A deeper prediction along a reference ray is a potential depth error.
    # Do not explain it away as an occluder. No GT segmentation is required.
    gt_rays = np.zeros_like(depth, dtype=np.bool_)
    gt_rays[reference_pixels] = True
    status = "visible"
    if not len(gt):
        status = "no_visible_reference"
    elif oa_points is None:
        status = "missing_prediction"
    result: dict[str, Any] = {
        "status": status,
        "reference_count": len(gt),
        "reference_rays": counts,
        **recovery,
    }
    if visible_region and len(gt):
        result["same_pixel_hits"] = {"oa": 0, "sg": 0}
    for name, points, threshold in (
        ("oa", oa_points, protocol.oa_threshold_m),
        ("sg", sg_points, protocol.sg_threshold_m),
    ):
        metrics = SurfaceMetrics.zero()
        count = 0
        recall = 0.0 if n_supported else None
        if points is not None and len(gt):
            rays, pred = _front(points, camera)
            visible = gt_rays[rays]
            if not visible_region:
                visible |= pred[:, 2] <= depth[rays] + OCCLUSION_MARGIN_M
            selected = pred[visible]
            count = len(selected)
            if count:
                if visible_region:
                    # Both first-hit lists are sorted by pixel. A neighbor in
                    # another pixel cannot cover an absent or incorrect hit.
                    indices = np.searchsorted(reference_pixels, rays[visible])
                    distance = np.linalg.norm(selected - gt[indices], axis=1)
                    result["same_pixel_hits"][name] = int((distance < threshold).sum())
                metrics = surface_metrics(
                    selected, gt, threshold, protocol.nn_chunk_size
                )
                if n_supported == len(gt):
                    recall = metrics.recall
                elif n_supported:
                    distances, _ = nearest_neighbor(
                        gt[supported], selected, protocol.nn_chunk_size
                    )
                    recall = float(np.mean(distances < threshold))
        result[name + "_count"] = count
        result[name] = metrics.to_dict()
        result[name + "_consistent_recall"] = recall
    return result


def summarize_same_pixel(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Report pixel counts and frame → object → sequence macro recall."""
    groups: dict[str, dict[str, list[list[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    hits = {"oa": 0, "sg": 0}
    for row in rows:
        n = row["reference_count"]
        if not n:
            continue
        recalls = []
        for mode in hits:
            count = row["same_pixel_hits"][mode]
            if not 0 <= count <= row[mode + "_count"] <= n:
                raise ValueError("Invalid visible-region pixel counts")
            hits[mode] += count
            recalls.append(count / n)
        groups[row["sequence_id"]][row["object_id"]].append(recalls)
    means = [
        np.mean([np.mean(track, axis=0) for track in objects.values()], axis=0)
        for objects in groups.values()
    ]
    return {
        "hits": hits,
        "macro_recall": dict(zip(hits, np.mean(means, axis=0).tolist(), strict=True))
        if means
        else None,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Macro-mean over supported frames, then objects, then sequences."""
    groups: dict[str, dict[str, list[list[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    modes = ("oa", "sg")
    fields = ("precision", "recall", "fscore")
    counts: Counter[str] = Counter()
    rays: Counter[str] = Counter()
    consistent: dict[str, dict[str, list[list[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen = set()
    for row in rows:
        sid, oid = row["sequence_id"], row["object_id"]
        key = (sid, oid, row["frame_index"])
        if key in seen:
            raise ValueError("Duplicate observation")
        seen.add(key)
        if "reference_rays" in row:
            rays.update(row["reference_rays"])
            if row["reference_rays"]["consistent"]:
                consistent[sid][oid].append(
                    [row[m + "_consistent_recall"] for m in modes]
                )
        if row["reference_count"] == 0:
            counts["no_visible_reference"] += 1
            continue
        counts[row["source_status"]] += 1
        groups[sid][oid].append([row[m][f] for m in modes for f in fields])

    def unpack(values: Points) -> dict[str, dict[str, float]]:
        return {
            m: {f: float(values[3 * i + j]) for j, f in enumerate(fields)}
            for i, m in enumerate(modes)
        }

    sequences = {}
    means = []
    for sid, objects in sorted(groups.items()):
        avg = np.mean([np.mean(v, axis=0) for v in objects.values()], axis=0)
        means.append(avg)
        sequences[sid] = dict(
            tracks=len(objects),
            observations=sum(map(len, objects.values())),
            **unpack(avg),
        )
    result: dict[str, Any] = dict(
        total=len(rows),
        supported=len(rows) - counts["no_visible_reference"],
        counts=dict(counts),
        sequences=sequences,
        macro=unpack(np.mean(means, axis=0)) if means else None,
    )
    # Historical v1 rows do not contain ray diagnostics.
    if not rays:
        return result
    if any("reference_rays" not in row for row in rows):
        raise ValueError("Incomplete reference ray diagnostics")
    supported_means = [
        np.mean([np.mean(v, axis=0) for v in tracks.values()], axis=0)
        for tracks in consistent.values()
    ]
    result.update(
        reference_rays=dict(rays),
        consistent_observations=sum(
            len(v) for tracks in consistent.values() for v in tracks.values()
        ),
        consistent_recall=(
            dict(zip(modes, np.mean(supported_means, axis=0).tolist(), strict=True))
            if supported_means
            else None
        ),
    )
    return result
