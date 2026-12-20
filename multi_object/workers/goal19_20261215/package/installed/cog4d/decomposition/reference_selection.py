"""Auditable reference-frame selection policies for object completion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

ReferencePolicy = Literal[
    "sam4d_compat",
    "cog4d_quality",
    "cog4d_stable",
    "cog4d_silhouette",
    "cog4d_silhouette_fallback",
]
ReferenceStatus = Literal["selected", "rejected"]


@dataclass(frozen=True)
class BorderStatistics:
    """Mask truncation evidence measured in image space."""

    mask_pixels: int
    bbox_xyxy: tuple[int, int, int, int] | None
    touched_sides: tuple[str, ...]
    border_band_ratio: float
    edge_pixel_ratio: float


@dataclass(frozen=True)
class ReferenceCandidateInput:
    """Array-independent statistics for one track observation."""

    frame_id: str
    frame_index: int
    mask_pixels: int
    geometry_valid_support: int
    confidence_valid_support: int | None = None
    excluded_overlap_ratio: float = 0.0
    border_band_ratio: float = 0.0
    bbox_touched_sides: tuple[str, ...] = ()
    suppressed: bool = False
    mask_available: bool = True
    pointmap_available: bool = True
    shape_matches: bool = True
    matching_valid_support: int | None = None
    silhouette: SilhouetteSupport | None = None

    def __post_init__(self) -> None:
        if not str(self.frame_id):
            raise ValueError("frame_id must be non-empty")
        if int(self.frame_index) < 0:
            raise ValueError("frame_index must be non-negative")
        counts = (int(self.mask_pixels), int(self.geometry_valid_support))
        if any(value < 0 for value in counts):
            raise ValueError("mask and support counts must be non-negative")
        if self.geometry_valid_support > self.mask_pixels:
            raise ValueError("geometry_valid_support cannot exceed mask_pixels")
        if self.silhouette and self.silhouette.pixels > self.mask_pixels:
            raise ValueError("owned area cannot exceed the raw mask")
        if (
            self.matching_valid_support is not None
            and not 0 <= self.matching_valid_support <= self.geometry_valid_support
        ):
            raise ValueError("matching support must lie within valid geometry")
        if self.confidence_valid_support is not None:
            confidence_support = int(self.confidence_valid_support)
            if (
                confidence_support < 0
                or confidence_support > self.geometry_valid_support
            ):
                raise ValueError(
                    "confidence_valid_support must be within geometry-valid support"
                )
        for name, value in (
            ("excluded_overlap_ratio", self.excluded_overlap_ratio),
            ("border_band_ratio", self.border_band_ratio),
        ):
            if not np.isfinite(value) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        allowed_sides = {"left", "right", "top", "bottom"}
        if not set(self.bbox_touched_sides).issubset(allowed_sides):
            raise ValueError("bbox_touched_sides contains an unsupported side")


@dataclass(frozen=True)
class ReferenceSelectionConfig:
    """Thresholds shared by the reference policies."""

    min_track_frames: int = 1
    min_track_consecutive_frames: int = 1
    min_valid_support: int = 1
    min_valid_ratio: float = 0.0
    max_excluded_overlap: float = 1.0
    max_border_band_ratio: float = 1.0
    reject_any_border_touch: bool = False

    def __post_init__(self) -> None:
        if int(self.min_track_frames) < 1:
            raise ValueError("min_track_frames must be at least one")
        if int(self.min_track_consecutive_frames) < 1:
            raise ValueError("min_track_consecutive_frames must be at least one")
        if int(self.min_valid_support) < 0:
            raise ValueError("min_valid_support must be non-negative")
        for name, value in (
            ("min_valid_ratio", self.min_valid_ratio),
            ("max_excluded_overlap", self.max_excluded_overlap),
            ("max_border_band_ratio", self.max_border_band_ratio),
        ):
            if not np.isfinite(value) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")


@dataclass(frozen=True)
class CandidateEvaluation:
    """One candidate's policy-specific support and terminal eligibility."""

    candidate: ReferenceCandidateInput
    eligible: bool
    reason: str
    valid_support: int
    valid_ratio: float


@dataclass(frozen=True)
class ReferenceSelection:
    """Preferred reference plus a complete candidate audit trail."""

    policy: ReferencePolicy
    status: ReferenceStatus
    preferred_frame_id: str | None
    preferred_frame_index: int | None
    ordered_eligible_frame_ids: tuple[str, ...]
    reason: str
    evaluations: tuple[CandidateEvaluation, ...]


def mask_border_statistics(
    mask: ArrayLike,
    *,
    band_ratio: float = 0.02,
) -> BorderStatistics:
    """Compute source-compatible mask border statistics with pure NumPy."""

    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask_array.shape}")
    if not np.isfinite(band_ratio) or not 0.0 <= float(band_ratio) <= 0.5:
        raise ValueError("band_ratio must be finite and in [0, 0.5]")
    area = int(np.count_nonzero(mask_array))
    if area == 0:
        return BorderStatistics(0, None, (), 0.0, 0.0)

    height, width = mask_array.shape
    ys, xs = np.nonzero(mask_array)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    side_flags = (
        ("left", x0 == 0),
        ("right", x1 == width - 1),
        ("top", y0 == 0),
        ("bottom", y1 == height - 1),
    )
    touched_sides = tuple(name for name, touched in side_flags if touched)
    band_x = max(1, int(round(width * float(band_ratio))))
    band_y = max(1, int(round(height * float(band_ratio))))
    border = np.zeros_like(mask_array, dtype=bool)
    border[:band_y, :] = True
    border[-band_y:, :] = True
    border[:, :band_x] = True
    border[:, -band_x:] = True
    edge_pixels = int(
        mask_array[0, :].sum()
        + mask_array[-1, :].sum()
        + mask_array[:, 0].sum()
        + mask_array[:, -1].sum()
    )
    return BorderStatistics(
        mask_pixels=area,
        bbox_xyxy=(x0, y0, x1, y1),
        touched_sides=touched_sides,
        border_band_ratio=float(np.count_nonzero(mask_array & border)) / float(area),
        edge_pixel_ratio=float(edge_pixels) / float(area),
    )


def _normalize_label(label: str | None) -> str:
    if label is None:
        return ""
    return str(label).strip().lower().replace("_", "-").replace(" ", "-")


def _is_border_truncated(
    candidate: ReferenceCandidateInput,
    *,
    policy: ReferencePolicy,
    config: ReferenceSelectionConfig,
    track_label: str | None,
) -> bool:
    touched = set(candidate.bbox_touched_sides)
    if not touched:
        return False
    if policy == "sam4d_compat":
        label = _normalize_label(track_label)
        if label in {"sofa", "table", "bed"}:
            return True
        if label == "chair" and touched.intersection({"left", "right", "top"}):
            return True
    reject_any_touch = policy != "sam4d_compat" and config.reject_any_border_touch
    return bool(
        reject_any_touch or candidate.border_band_ratio > config.max_border_band_ratio
    )


def _support_for_policy(
    candidate: ReferenceCandidateInput,
    policy: ReferencePolicy,
) -> tuple[int, str]:
    if policy == "sam4d_compat":
        return int(candidate.geometry_valid_support), ""
    if candidate.confidence_valid_support is None:
        return 0, "missing_confidence_support"
    return int(candidate.confidence_valid_support), ""


def _evaluate_candidate(
    candidate: ReferenceCandidateInput,
    *,
    policy: ReferencePolicy,
    config: ReferenceSelectionConfig,
    track_label: str | None,
    use_matching: bool = False,
) -> CandidateEvaluation:
    support, support_reason = _support_for_policy(candidate, policy)
    if use_matching and candidate.matching_valid_support is not None:
        support, support_reason = candidate.matching_valid_support, ""
    ratio = (
        float(support) / float(candidate.mask_pixels) if candidate.mask_pixels else 0.0
    )
    reason = ""
    if candidate.suppressed:
        reason = "suppressed_observation"
    elif not candidate.mask_available:
        reason = "missing_mask"
    elif candidate.mask_pixels == 0:
        reason = "empty_mask"
    elif not candidate.pointmap_available:
        reason = "missing_pointmap"
    elif not candidate.shape_matches:
        reason = "shape_mismatch"
    elif candidate.excluded_overlap_ratio > config.max_excluded_overlap:
        reason = "excessive_excluded_overlap"
    elif support_reason:
        reason = support_reason
    elif support < config.min_valid_support or ratio < config.min_valid_ratio:
        reason = "insufficient_valid_support"
    elif _is_border_truncated(
        candidate,
        policy=policy,
        config=config,
        track_label=track_label,
    ):
        reason = "border_truncated"
    return CandidateEvaluation(
        candidate=candidate,
        eligible=not reason,
        reason=reason,
        valid_support=support,
        valid_ratio=ratio,
    )


def _max_consecutive_frames(candidates: Sequence[ReferenceCandidateInput]) -> int:
    indices = sorted(
        {candidate.frame_index for candidate in candidates if not candidate.suppressed}
    )
    best = 0
    current = 0
    previous: int | None = None
    for index in indices:
        current = current + 1 if previous is None or index == previous + 1 else 1
        best = max(best, current)
        previous = index
    return best


@dataclass(frozen=True)
class SilhouetteSupport:
    """Owned area and typical positive camera depth from the RGB pointmap."""

    pixels: int
    depth: float

    def __post_init__(self) -> None:
        if self.pixels < 0 or not np.isfinite(self.depth) or self.depth < 0:
            raise ValueError("invalid silhouette support")


def silhouette_support(mask: ArrayLike, pointmap: ArrayLike) -> SilhouetteSupport:
    """Use evenly spaced owned pixels, independent of the matching threshold."""
    m, xyz = np.asarray(mask), np.asarray(pointmap)
    if m.dtype != np.bool_ or m.ndim != 2 or xyz.shape != (*m.shape, 3):
        raise ValueError("expected a boolean mask and a matching XYZ pointmap")
    indices = np.flatnonzero(m)
    take = indices[:: max(1, len(indices) // 1024)]
    z = xyz.reshape(-1, 3)[take, 2]
    valid = z[np.isfinite(z) & (z > 0)]
    return SilhouetteSupport(
        len(indices), float(np.median(valid)) if len(valid) else 0.0
    )


def _rank_silhouettes(eligible: list[CandidateEvaluation]) -> None:
    """Favor sustained projected area after accounting for camera distance.

    Only re-order accepted candidates. Preserve the original order if no
    usable depth is available. Adjacent indices refer to actual video frames.
    """
    depths = [
        s.depth
        for row in eligible
        if (s := row.candidate.silhouette) and s.depth > 0 and s.pixels
    ]
    if not depths:
        return
    typical = median(depths)
    area = {}
    for row in eligible:
        c = row.candidate
        support = c.silhouette
        value = 0.0
        if support and support.pixels:
            # Area times ownership fraction. Cap the influence of distant outliers.
            value = support.pixels**2 / c.mask_pixels
            value *= min(1.25, support.depth / typical) ** 2
            if c.bbox_touched_sides:
                value *= 0.25
        area[c.frame_index] = value

    def rank(row: CandidateEvaluation) -> tuple[float, int]:
        i = row.candidate.frame_index
        near = median(area[j] for j in range(i - 2, i + 3) if j in area)
        return -((area[i] * near) ** 0.5), i

    eligible.sort(key=rank)


def _rank_stable_windows(eligible: list[CandidateEvaluation]) -> None:
    """Rank by the weakest visible support across three consecutive frames.

    A large mask with sparse confident geometry gets discounted by its coverage.
    Missing or rejected neighbors give zero temporal support. Stable sorting
    retains the quality order for ties and tracks without a complete window.
    """
    quality = {
        row.candidate.frame_index: row.valid_support
        * row.valid_ratio
        * (1.0 - row.candidate.excluded_overlap_ratio)
        for row in eligible
    }

    def window_support(row: CandidateEvaluation) -> float:
        index = row.candidate.frame_index
        return min(
            quality.get(index - 1, 0.0), quality[index], quality.get(index + 1, 0.0)
        )

    eligible.sort(key=window_support, reverse=True)


def select_reference(
    candidates: Sequence[ReferenceCandidateInput],
    *,
    policy: ReferencePolicy,
    config: ReferenceSelectionConfig | None = None,
    track_label: str | None = None,
    reference_fallback: bool = False,
) -> ReferenceSelection:
    """Select and order reference candidates under one named policy."""

    if policy not in {
        "sam4d_compat",
        "cog4d_quality",
        "cog4d_stable",
        "cog4d_silhouette",
        "cog4d_silhouette_fallback",
    }:
        raise ValueError(f"unsupported reference policy: {policy!r}")
    selection_config = config or ReferenceSelectionConfig()
    rows = tuple(candidates)
    frame_indices = [row.frame_index for row in rows]
    if len(set(frame_indices)) != len(frame_indices):
        raise ValueError("reference candidates must have unique frame_index values")
    evaluations = tuple(
        _evaluate_candidate(
            row,
            policy=policy,
            config=selection_config,
            track_label=track_label,
        )
        for row in rows
    )
    usable_track_rows = tuple(row for row in rows if not row.suppressed)
    track_reason = ""
    if len(usable_track_rows) < selection_config.min_track_frames:
        track_reason = "insufficient_track_length"
    elif _max_consecutive_frames(rows) < selection_config.min_track_consecutive_frames:
        track_reason = "insufficient_consecutive_visibility"

    eligible = [evaluation for evaluation in evaluations if evaluation.eligible]
    recovered = False
    if (
        reference_fallback
        and not eligible
        and not track_reason
        and policy != "sam4d_compat"
    ):
        retry = tuple(
            _evaluate_candidate(
                row,
                policy=policy,
                config=selection_config,
                track_label=track_label,
                use_matching=True,
            )
            for row in rows
        )
        eligible = [row for row in retry if row.eligible]
        if eligible:
            evaluations = retry
            recovered = True
    if policy == "sam4d_compat":
        eligible.sort(
            key=lambda row: (
                -row.valid_support,
                row.candidate.frame_index,
                row.candidate.frame_id,
            )
        )
    else:
        eligible.sort(
            key=lambda row: (
                -row.valid_support,
                -row.valid_ratio,
                row.candidate.frame_index,
                row.candidate.frame_id,
            )
        )

    if policy == "cog4d_stable" or (
        policy == "cog4d_silhouette_fallback" and not recovered
    ):
        _rank_stable_windows(eligible)
    elif policy in {"cog4d_silhouette", "cog4d_silhouette_fallback"}:
        _rank_silhouettes(eligible)

    if track_reason or not eligible:
        return ReferenceSelection(
            policy=policy,
            status="rejected",
            preferred_frame_id=None,
            preferred_frame_index=None,
            ordered_eligible_frame_ids=tuple(
                row.candidate.frame_id for row in eligible
            ),
            reason=track_reason or "no_usable_reference",
            evaluations=evaluations,
        )
    preferred = eligible[0].candidate
    return ReferenceSelection(
        policy=policy,
        status="selected",
        preferred_frame_id=preferred.frame_id,
        preferred_frame_index=preferred.frame_index,
        ordered_eligible_frame_ids=tuple(row.candidate.frame_id for row in eligible),
        reason="",
        evaluations=evaluations,
    )


__all__ = [
    "BorderStatistics",
    "CandidateEvaluation",
    "ReferenceCandidateInput",
    "ReferencePolicy",
    "ReferenceSelection",
    "ReferenceSelectionConfig",
    "SilhouetteSupport",
    "silhouette_support",
    "mask_border_statistics",
    "select_reference",
]
