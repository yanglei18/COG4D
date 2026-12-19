"""Plan additional SAM3D inputs from one sequence of foundation artifacts."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from cog4d.completion.proposals import (
    reference_evidence,
    select_quartile_references,
    select_stable_reference,
)
from cog4d.contracts import (
    CanonicalObjectRecord,
    CompletionCandidate,
    CompletionManifest,
    CompletionStatus,
    GeometryManifest,
    ObjectTrackRecord,
    ReferenceDecision,
    SequenceManifest,
    TrackManifest,
    TrackStatus,
    json_sha256,
)
from cog4d.decomposition.reference_selection import (
    ReferenceCandidateInput,
    ReferenceSelectionConfig,
    mask_border_statistics,
    select_reference,
)
from cog4d.visualization.artifacts import ArtifactLoader


@dataclass(frozen=True)
class Proposal:
    reference: CompletionCandidate
    seed: int


@dataclass(frozen=True)
class TrackPlan:
    track_id: int
    track_uid: str
    source: Literal["primary", "recovery"]
    baseline: int
    stable: int | None
    anchor: int | None
    proposals: tuple[Proposal, ...]
    quartiles: tuple[Proposal, ...]


@dataclass(frozen=True)
class Foundation:
    loader: ArtifactLoader
    sequence: SequenceManifest
    geometry: GeometryManifest
    tracks: TrackManifest
    objects: Mapping[str, CanonicalObjectRecord]
    decisions: Mapping[str, ReferenceDecision]

    @classmethod
    def read(cls, root: Path) -> Foundation:
        loader = ArtifactLoader(root)
        sequence = SequenceManifest.read_json(root / "inputs/sequence_manifest.json")
        geometry = GeometryManifest.read_json(
            loader.root_file("geometry_manifest.json")
        )
        tracks = TrackManifest.read_json(loader.root_file("track_manifest.json"))
        completion = CompletionManifest.read_json(
            loader.root_file("completion_manifest.json")
        )
        digest = json_sha256(sequence)
        for manifest in (geometry, tracks, completion):
            if (
                manifest.sequence_id != sequence.sequence_id
                or manifest.input_manifest_sha256 != digest
            ):
                raise ValueError("Foundation artifacts do not describe the same input")
        if tuple(f.frame_id for f in geometry.frames) != sequence.ordered_frame_ids:
            raise ValueError("Point maps do not match input frames")
        ids = {track.track_uid: track.track_id for track in tracks.tracks}
        for obj in completion.objects:
            if ids.get(obj.track_uid) != obj.track_id:
                raise ValueError("Completion and tracking identities differ")
        return cls(
            loader,
            sequence,
            geometry,
            tracks,
            {
                o.track_uid: o
                for o in completion.objects
                if o.status == CompletionStatus.SUCCESS
            },
            {d.track_uid: d for d in tracks.reference_decisions},
        )


def choose_anchor(
    rows: list[ReferenceCandidateInput], config: ReferenceSelectionConfig
) -> int | None:
    """Rank all usable masks by finite positive geometry, including weak matches."""
    return select_reference(
        rows, policy="sam4d_compat", config=config
    ).preferred_frame_index


def _plan_track(
    run: Foundation,
    track: ObjectTrackRecord,
    source: Literal["primary", "recovery"],
    config: ReferenceSelectionConfig,
    seeds: tuple[int, ...],
    expand: bool,
) -> TrackPlan:
    obj = run.objects[track.track_uid]
    accepted = {
        row.frame_index: row.frame_id
        for row in run.decisions[track.track_uid].candidates
        if row.accepted
    }
    candidates: dict[int, CompletionCandidate] = {}
    areas: dict[int, int] = {}
    anchors = []
    evidence = []
    for obs in track.observations:
        i = obs.frame_index
        if (
            i >= len(run.sequence.frames)
            or run.sequence.frames[i].frame_id != obs.frame_id
        ):
            raise ValueError("Track observation does not match input frame")
        if obs.raw_mask is None:
            continue
        frame = run.sequence.frames[i]
        pointmap = run.geometry.frames[i].local_raw
        raw = run.loader.array(obs.raw_mask)
        xyz = run.loader.array(pointmap)
        if raw.dtype != np.bool_ or xyz.shape != (*raw.shape, 3):
            raise ValueError("Expected a boolean mask on the point map grid")
        area = int(raw.sum())
        if area != obs.mask_pixel_count:
            raise ValueError("Mask area differs from observation")
        pixels = xyz[raw]
        valid = int(
            np.count_nonzero(np.isfinite(pixels).all(axis=1) & (pixels[:, 2] > 0))
        )
        border = mask_border_statistics(raw)
        anchors.append(
            ReferenceCandidateInput(
                frame.frame_id,
                i,
                area,
                valid,
                border_band_ratio=border.border_band_ratio,
                bbox_touched_sides=border.touched_sides,
            )
        )
        if i not in accepted:
            continue
        if accepted[i] != obs.frame_id or obs.owned_mask is None:
            raise ValueError("Incomplete accepted reference")
        owned = run.loader.array(obs.owned_mask)
        if (
            owned.dtype != np.bool_
            or owned.shape != raw.shape
            or np.any(np.logical_and(owned, np.logical_not(raw)))
        ):
            raise ValueError("Owned mask must be a subset of the raw mask")
        evidence.append(reference_evidence(i, area, obs.touches_border, owned, xyz))
        areas[i] = area
        candidates[i] = CompletionCandidate(
            frame_id=frame.frame_id,
            frame_index=i,
            rgb_path=frame.rgb_path,
            rgb_sha256=frame.sha256,
            mask_path=obs.raw_mask.path,
            mask_sha256=obs.raw_mask.sha256,
            pointmap_path=pointmap.path,
            pointmap_sha256=pointmap.sha256,
        )
    if candidates.keys() != accepted.keys() or not obj.actual_reference_frame:
        raise ValueError("Accepted references are missing from the track")
    baseline = run.sequence.frame(obj.actual_reference_frame).frame_index
    if baseline not in candidates:
        raise ValueError("Actual completion reference was not accepted")
    stable = (
        select_stable_reference(evidence)
        if any(r.depth > 0 for r in evidence)
        else None
    )
    indices = (
        (baseline,) if stable is None or stable == baseline else (baseline, stable)
    )
    jobs = tuple(Proposal(candidates[i], s) for s in seeds for i in indices)
    quartiles: tuple[Proposal, ...] = ()
    if expand:
        quartiles = tuple(
            Proposal(candidates[i], seeds[0])
            for i in select_quartile_references(areas, skip_short=True)
        )
    return TrackPlan(
        track.track_id,
        track.track_uid,
        source,
        baseline,
        stable,
        choose_anchor(anchors, config),
        jobs,
        quartiles,
    )


DEFAULT_ANCHOR_CONFIG = ReferenceSelectionConfig(
    min_track_frames=2,
    min_track_consecutive_frames=2,
    min_valid_support=200,
)


def plan_completion(
    primary: Foundation,
    *,
    recovery: Foundation | None = None,
    quartile_tokens: Collection[str] = (),
    seeds: tuple[int, ...] = (0, 42),
    anchor_config: ReferenceSelectionConfig = DEFAULT_ANCHOR_CONFIG,
) -> tuple[TrackPlan, ...]:
    """Keep successful tracks and recover only missing instances on identical RGB."""
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or not 0 <= s <= 2**32 - 1 for s in seeds)
    ):
        raise ValueError("Expected unique unsigned 32-bit seeds")
    fallback = {}
    if recovery is not None:
        if recovery.sequence != primary.sequence:
            raise ValueError("Recovery must use the same input sequence")
        fallback = {t.track_uid: t for t in recovery.tracks.tracks}
    output = []
    for track in primary.tracks.tracks:
        origin: Literal["primary", "recovery"] = "primary"
        run = primary
        uid = track.track_uid
        if uid not in primary.objects:
            if recovery is None or uid not in recovery.objects:
                continue
            other = fallback[uid]
            if (other.query_id, other.camera_id) != (track.query_id, track.camera_id):
                raise ValueError("Recovery track has a different query or camera")
            origin, run, track = "recovery", recovery, other
        if track.status != TrackStatus.SELECTED:
            raise ValueError("Completion on an unselected track")
        output.append(
            _plan_track(
                run,
                track,
                origin,
                anchor_config,
                seeds,
                track.track_token is not None and track.track_token in quartile_tokens,
            )
        )
    return tuple(output)
