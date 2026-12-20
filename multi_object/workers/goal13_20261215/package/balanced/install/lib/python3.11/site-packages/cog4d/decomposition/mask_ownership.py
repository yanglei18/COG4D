"""Deterministic ownership resolution for overlapping track masks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class OwnershipResult:
    """Raw masks plus a unique, deterministic owner for claimable pixels."""

    track_ids: tuple[int, ...]
    scores: NDArray[np.float64]
    raw_masks: NDArray[np.bool_]
    owned_masks: NDArray[np.bool_]
    owner_track_id: NDArray[np.int64]
    raw_foreground_union: NDArray[np.bool_]
    overlap_mask: NDArray[np.bool_]
    priority_track_ids: tuple[int, ...]
    unowned_id: int

    @property
    def owned_foreground_union(self) -> NDArray[np.bool_]:
        result = np.asarray(np.any(self.owned_masks, axis=0), dtype=np.bool_)
        result.setflags(write=False)
        return result


def _readonly(array: NDArray[np.generic]) -> NDArray[np.generic]:
    result = np.asarray(array).copy()
    result.setflags(write=False)
    return result


def _normalize_track_id(value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("boolean values are not valid track IDs")
    if isinstance(value, (int, np.integer)):
        track_id = int(value)
    elif isinstance(value, str):
        try:
            track_id = int(value.strip())
        except ValueError as exc:
            raise ValueError(f"track ID must be integer-like, got {value!r}") from exc
    else:
        raise ValueError(
            f"track ID must be an integer or decimal string, got {value!r}"
        )
    if track_id < 0 or track_id > np.iinfo(np.int64).max:
        raise ValueError(f"track ID is outside the supported int64 range: {track_id}")
    return track_id


def _stack_masks(
    raw_masks: ArrayLike | Mapping[object, ArrayLike],
    track_ids: Sequence[int | str] | None,
) -> tuple[NDArray[np.bool_], tuple[int, ...]]:
    if isinstance(raw_masks, Mapping):
        if track_ids is not None:
            raise ValueError("track_ids must be omitted when raw_masks is a mapping")
        normalized: dict[int, NDArray[np.bool_]] = {}
        for key, value in raw_masks.items():
            track_id = _normalize_track_id(key)
            if track_id in normalized:
                raise ValueError(f"duplicate normalized track ID: {track_id}")
            mask = np.asarray(value, dtype=bool)
            if mask.ndim != 2:
                raise ValueError(
                    f"mask for track {track_id} must be 2D, got {mask.shape}"
                )
            normalized[track_id] = mask
        if not normalized:
            raise ValueError("a mask mapping must contain at least one track")
        ids = tuple(sorted(normalized))
        shape = normalized[ids[0]].shape
        for track_id in ids:
            if normalized[track_id].shape != shape:
                raise ValueError(
                    "all masks must share one shape; "
                    f"track {track_id} has {normalized[track_id].shape}, "
                    f"expected {shape}"
                )
        return np.stack([normalized[track_id] for track_id in ids]), ids

    masks = np.asarray(raw_masks, dtype=bool)
    if masks.ndim != 3:
        raise ValueError(f"raw_masks must have shape [N, H, W], got {masks.shape}")
    count = int(masks.shape[0])
    ids = (
        tuple(range(count))
        if track_ids is None
        else tuple(_normalize_track_id(value) for value in track_ids)
    )
    if len(ids) != count:
        raise ValueError(f"track_ids must contain {count} entries, got {len(ids)}")
    if len(set(ids)) != count:
        raise ValueError("track_ids must be unique after integer normalization")
    return masks, ids


def _normalize_scores(
    scores: Sequence[float] | Mapping[object, float] | None,
    track_ids: tuple[int, ...],
) -> NDArray[np.float64]:
    if scores is None:
        return np.zeros(len(track_ids), dtype=np.float64)
    if isinstance(scores, Mapping):
        normalized: dict[int, float] = {}
        for key, value in scores.items():
            track_id = _normalize_track_id(key)
            if track_id in normalized:
                raise ValueError(f"duplicate normalized score track ID: {track_id}")
            score = float(value)
            if not np.isfinite(score):
                raise ValueError(f"score for track {track_id} must be finite")
            normalized[track_id] = score
        return np.asarray(
            [normalized.get(track_id, -np.inf) for track_id in track_ids],
            dtype=np.float64,
        )

    values = np.asarray(tuple(scores), dtype=np.float64)
    if values.shape != (len(track_ids),):
        raise ValueError(
            f"scores must contain {len(track_ids)} entries, got shape {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("all provided scores must be finite")
    return values


def resolve_mask_ownership(
    raw_masks: ArrayLike | Mapping[object, ArrayLike],
    *,
    track_ids: Sequence[int | str] | None = None,
    scores: Sequence[float] | Mapping[object, float] | None = None,
    claimable_mask: ArrayLike | None = None,
    unowned_id: int = -1,
) -> OwnershipResult:
    """Assign every claimable foreground pixel to exactly one track.

    Overlap priority is SAM score descending, raw mask area ascending, then
    normalized numeric track ID ascending. Raw masks are never modified.
    """

    masks, ids = _stack_masks(raw_masks, track_ids)
    score_values = _normalize_scores(scores, ids)
    if int(unowned_id) in ids:
        raise ValueError("unowned_id must differ from every normalized track ID")
    shape = (int(masks.shape[1]), int(masks.shape[2]))
    if claimable_mask is None:
        claimable = np.ones(shape, dtype=bool)
    else:
        claimable = np.asarray(claimable_mask, dtype=bool)
        if claimable.shape != shape:
            raise ValueError(
                f"claimable_mask must have shape {shape}, got {claimable.shape}"
            )

    areas = np.count_nonzero(masks, axis=(1, 2))
    priority_indices = tuple(
        sorted(
            range(len(ids)),
            key=lambda index: (
                -float(score_values[index]),
                int(areas[index]),
                int(ids[index]),
            ),
        )
    )
    owner = np.full(shape, int(unowned_id), dtype=np.int64)
    owned = np.zeros_like(masks, dtype=bool)
    for index in priority_indices:
        available = owner == int(unowned_id)
        assigned = masks[index] & claimable & available
        owned[index] = assigned
        owner[assigned] = int(ids[index])

    raw_union = np.any(masks, axis=0)
    overlap = np.count_nonzero(masks, axis=0) > 1
    return OwnershipResult(
        track_ids=ids,
        scores=np.asarray(_readonly(score_values), dtype=np.float64),
        raw_masks=np.asarray(_readonly(masks), dtype=bool),
        owned_masks=np.asarray(_readonly(owned), dtype=bool),
        owner_track_id=np.asarray(_readonly(owner), dtype=np.int64),
        raw_foreground_union=np.asarray(_readonly(raw_union), dtype=bool),
        overlap_mask=np.asarray(_readonly(overlap), dtype=bool),
        priority_track_ids=tuple(ids[index] for index in priority_indices),
        unowned_id=int(unowned_id),
    )


__all__ = ["OwnershipResult", "resolve_mask_ownership"]
