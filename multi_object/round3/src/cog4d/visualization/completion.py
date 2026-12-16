"""Track-level completion views backed by persisted SAM3D artifacts."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np
from PIL import Image

from cog4d.contracts import CompletionStatus
from cog4d.io.mesh import read_ascii_ply_vertices
from cog4d.visualization.artifacts import VisualizationSource
from cog4d.visualization.drawing import labeled_grid, overlay_masks, stable_track_color
from cog4d.visualization.inputs import load_external_rgb
from cog4d.visualization.models import CompletionRecord, ImageRecord
from cog4d.visualization.output import save_image
from cog4d.visualization.spatial import render_colored_points


def render_track_completions(
    source: VisualizationSource,
    output_root: Path,
    *,
    frame_ids: Collection[str] | None = None,
    track_uids: Collection[str] | None = None,
) -> tuple[tuple[ImageRecord, ...], tuple[CompletionRecord, ...], tuple[str, ...]]:
    """Show the selected reference observation beside its canonical geometry."""

    if source.completion is None:
        return (), (), ()
    selected_frames = set(frame_ids) if frame_ids is not None else None
    selected_tracks = set(track_uids) if track_uids is not None else None
    frame_by_id = {item.frame_id: item for item in source.sequence.frames}
    track_by_uid = {item.track_uid: item for item in source.tracks.tracks}
    images: list[ImageRecord] = []
    records: list[CompletionRecord] = []
    warnings: list[str] = []

    for completed in source.completion.objects:
        if selected_tracks is not None and completed.track_uid not in selected_tracks:
            continue
        if completed.status is not CompletionStatus.SUCCESS or completed.mesh is None:
            warnings.append(
                f"track {completed.track_uid} has no successful canonical geometry"
            )
            continue
        reference_id = completed.actual_reference_frame
        if reference_id is None or reference_id not in frame_by_id:
            raise ValueError(
                f"completion reference is unavailable for {completed.track_uid}"
            )
        if selected_frames is not None and reference_id not in selected_frames:
            continue
        track = track_by_uid.get(completed.track_uid)
        if track is None:
            raise ValueError(
                f"completion references unknown track {completed.track_uid}"
            )
        frame = frame_by_id[reference_id]
        observation = next(
            (item for item in track.observations if item.frame_id == reference_id),
            None,
        )
        if observation is None:
            raise ValueError(
                f"completion reference has no track observation: {completed.track_uid}"
            )
        mask_artifact = observation.raw_mask
        if mask_artifact is None:
            raise ValueError(
                "completion reference has no mask: "
                f"{completed.track_uid}/{reference_id}"
            )
        mask = np.asarray(source.loader.array(mask_artifact))
        if mask.dtype != np.dtype(np.bool_) or mask.ndim != 2:
            raise ValueError("completion reference mask must be boolean [H, W]")
        rgb = load_external_rgb(source, frame.frame_index).resize(
            (mask.shape[1], mask.shape[0]),
            Image.Resampling.BILINEAR,
        )
        reference = overlay_masks(
            rgb,
            [(mask, stable_track_color(completed.track_uid))],
        )

        mesh_path = source.loader.path(completed.mesh.artifact)
        vertices, vertex_colors = read_ascii_ply_vertices(mesh_path)
        if len(vertices) != completed.mesh.vertex_count:
            raise ValueError(
                f"canonical mesh vertex count mismatch for {completed.track_uid}"
            )
        if vertex_colors is None:
            vertex_colors = np.tile(
                np.asarray(stable_track_color(completed.track_uid), dtype=np.uint8),
                (len(vertices), 1),
            )
        canonical = render_colored_points(
            vertices,
            vertex_colors,
            width=620,
            height=520,
        )
        overview = labeled_grid(
            (
                (f"SAM3D reference input: {reference_id}", reference),
                (
                    "Complete canonical geometry "
                    f"({completed.mesh.vertex_count} vertices)",
                    canonical,
                ),
            ),
            panel_width=460,
        )
        images.append(
            save_image(
                output_root,
                f"track_completion/{completed.track_uid}/overview.png",
                overview,
                kind="track_level_object_completion",
                frame_id=reference_id,
                track_uid=completed.track_uid,
            )
        )
        records.append(
            CompletionRecord(
                track_uid=completed.track_uid,
                reference_frame_id=reference_id,
                vertex_count=completed.mesh.vertex_count,
                face_count=completed.mesh.face_count,
                mesh_sha256=completed.mesh.artifact.sha256,
            )
        )
    return tuple(images), tuple(records), tuple(warnings)
