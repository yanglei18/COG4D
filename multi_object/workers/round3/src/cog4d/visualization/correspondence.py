"""MASt3R match and object-to-scene 3D lifting visualizations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection
from pathlib import Path

from PIL import Image

from cog4d.contracts import CorrespondenceHypothesis, PairMatchPayload, json_sha256
from cog4d.visualization.artifacts import VisualizationSource
from cog4d.visualization.drawing import (
    contact_sheet,
    draw_match_panel,
    labeled_grid,
)
from cog4d.visualization.models import CandidateRecord, ImageRecord
from cog4d.visualization.output import save_image
from cog4d.visualization.spatial import render_lifted_pairs, transform_canonical


def _selected_hypotheses(source: VisualizationSource) -> dict[tuple[str, int], str]:
    return {
        (track.track_uid, observation.frame_index): observation.hypothesis_sha256
        for track in source.grounded_tracks
        for observation in track.trajectory.observations
    }


def render_correspondences(
    source: VisualizationSource,
    output_root: Path,
    *,
    frame_ids: Collection[str] | None = None,
    track_uids: Collection[str] | None = None,
    max_matches: int = 200,
) -> tuple[tuple[ImageRecord, ...], tuple[CandidateRecord, ...], int]:
    if max_matches <= 0:
        raise ValueError("max_matches must be positive")
    selected_frames = set(frame_ids) if frame_ids is not None else None
    selected_tracks = set(track_uids) if track_uids is not None else None
    selected_hashes = _selected_hypotheses(source)
    has_grounding = bool(source.grounded_tracks)
    image_records: list[ImageRecord] = []
    candidate_records: list[CandidateRecord] = []
    grids: dict[
        tuple[str, str],
        list[tuple[int, str, Image.Image, bool | None]],
    ] = defaultdict(list)

    for record in source.hypotheses:
        if selected_frames is not None and record.frame_id not in selected_frames:
            continue
        if selected_tracks is not None and record.track_uid not in selected_tracks:
            continue
        pair = source.loader.contract(record.pair_match_payload, PairMatchPayload)
        hypothesis = source.loader.contract(
            record.correspondence_hypothesis,
            CorrespondenceHypothesis,
        )
        if (
            json_sha256(pair) != record.pair_match_payload_sha256
            or json_sha256(hypothesis) != record.hypothesis_sha256
        ):
            raise ValueError(
                "correspondence contract digest mismatch for "
                f"{record.track_uid}/{record.frame_id}/{record.candidate_index}"
            )
        if (
            pair.request.track_uid != record.track_uid
            or pair.request.frame_id != record.frame_id
            or pair.request.candidate_index != record.candidate_index
            or hypothesis.track_uid != record.track_uid
            or hypothesis.frame_id != record.frame_id
            or hypothesis.candidate_index != record.candidate_index
        ):
            raise ValueError(
                "correspondence identity mismatch for "
                f"{record.track_uid}/{record.frame_id}/{record.candidate_index}"
            )
        observation = source.loader.image(pair.request.observation_image)
        rendering = source.loader.image(pair.request.rendering_image)
        if observation.size != pair.request.observation_grid.processed_resolution:
            raise ValueError(
                f"observation grid mismatch for {record.track_uid}/{record.frame_id}"
            )
        if rendering.size != pair.request.rendering_grid.processed_resolution:
            raise ValueError(
                f"rendering grid mismatch for {record.track_uid}/{record.frame_id}"
            )
        matches = draw_match_panel(
            observation,
            rendering,
            pair.matches,
            observation_convention=pair.request.observation_grid.pixel_index_convention,
            rendering_convention=pair.request.rendering_grid.pixel_index_convention,
            observation_center_convention=(
                pair.request.observation_grid.pixel_center_convention
            ),
            rendering_center_convention=(
                pair.request.rendering_grid.pixel_center_convention
            ),
            max_matches=max_matches,
        )
        grid_matches = draw_match_panel(
            observation,
            rendering,
            pair.matches,
            observation_convention=pair.request.observation_grid.pixel_index_convention,
            rendering_convention=pair.request.rendering_grid.pixel_index_convention,
            observation_center_convention=(
                pair.request.observation_grid.pixel_center_convention
            ),
            rendering_center_convention=(
                pair.request.rendering_grid.pixel_center_convention
            ),
            max_matches=min(max_matches, 40),
            endpoint_radius=1,
        )
        match_panel = labeled_grid(
            ((f"MASt3R 2D matches (candidate {record.candidate_index})", matches),),
            panel_width=min(1000, matches.width),
        )

        canonical = source.loader.array(hypothesis.canonical_points)
        scene = source.loader.array(hypothesis.scene_points)
        weights = source.loader.array(hypothesis.weights)
        initialized = transform_canonical(canonical, pair.request.render_initialization)
        lifting = render_lifted_pairs(
            initialized,
            scene,
            weights,
            max_pairs=max_matches,
        )
        lifting_panel = labeled_grid(
            (("Object-to-scene 3D correspondence lifting", lifting),),
            panel_width=760,
        )

        selected_digest = selected_hashes.get((record.track_uid, record.frame_index))
        selected = (
            record.hypothesis_sha256 == selected_digest
            if has_grounding and selected_digest is not None
            else None
        )
        base = (
            f"correspondence/{record.track_uid}/{record.frame_id}/"
            f"candidate_{record.candidate_index:03d}"
        )
        image_records.append(
            save_image(
                output_root,
                f"{base}/matches_2d.png",
                match_panel,
                kind="mast3r_matches_2d",
                frame_id=record.frame_id,
                track_uid=record.track_uid,
                candidate_index=record.candidate_index,
            )
        )
        image_records.append(
            save_image(
                output_root,
                f"{base}/lifting_3d.png",
                lifting_panel,
                kind="object_to_scene_lifting_3d",
                frame_id=record.frame_id,
                track_uid=record.track_uid,
                candidate_index=record.candidate_index,
            )
        )
        candidate = CandidateRecord(
            track_uid=record.track_uid,
            frame_id=record.frame_id,
            frame_index=record.frame_index,
            candidate_index=record.candidate_index,
            raw_match_count=len(pair.matches),
            lifted_support_count=hypothesis.support_count,
            mean_confidence=hypothesis.mean_confidence,
            selected=selected,
            pair_match_sha256=record.pair_match_payload_sha256,
            hypothesis_sha256=record.hypothesis_sha256,
        )
        candidate_records.append(candidate)
        grids[(record.track_uid, record.frame_id)].append(
            (
                record.candidate_index,
                (
                    f"k={record.candidate_index}  raw={len(pair.matches)}  "
                    f"lifted={hypothesis.support_count}"
                ),
                grid_matches,
                selected,
            )
        )

    for (track_uid, frame_id), raw_panels in sorted(grids.items()):
        panels = tuple(
            (title, image, selected) for _, title, image, selected in sorted(raw_panels)
        )
        grid = contact_sheet(panels)
        image_records.append(
            save_image(
                output_root,
                f"correspondence/{track_uid}/{frame_id}/candidate_grid.png",
                grid,
                kind="correspondence_candidate_grid",
                frame_id=frame_id,
                track_uid=track_uid,
            )
        )
    return tuple(image_records), tuple(candidate_records), len(grids)
