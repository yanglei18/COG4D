"""Track-level joint-grounding summaries from persisted optimized states."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cog4d.contracts import GroundedObservation, PairMatchPayload
from cog4d.visualization.artifacts import VisualizationSource
from cog4d.visualization.drawing import contact_sheet, labeled_grid
from cog4d.visualization.models import GroundingRecord, ImageRecord
from cog4d.visualization.output import save_image

_CHART_COLORS = (
    (35, 103, 183),
    (219, 92, 62),
    (42, 155, 109),
)


def _sample_indices(count: int, limit: int) -> tuple[int, ...]:
    if count <= limit:
        return tuple(range(count))
    return tuple(int(item) for item in np.unique(np.linspace(0, count - 1, limit)))


def _line_chart(
    series: Sequence[tuple[str, Sequence[float], tuple[int, int, int]]],
    *,
    width: int = 520,
    height: int = 280,
) -> Image.Image:
    if not series or not any(values for _, values, _ in series):
        raise ValueError("line chart requires non-empty data")
    values = np.asarray(
        [value for _, items, _ in series for value in items],
        dtype=np.float64,
    )
    if not np.isfinite(values).all():
        raise ValueError("line chart values must be finite")
    low, high = float(values.min()), float(values.max())
    margin_left, margin_right, margin_top, margin_bottom = 54, 18, 24, 42
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.rectangle(
        (
            margin_left,
            margin_top,
            margin_left + plot_width,
            margin_top + plot_height,
        ),
        outline=(174, 181, 191),
        width=1,
    )
    draw.text((4, margin_top - 5), f"{high:.3g}", fill=(70, 77, 88), font=font)
    draw.text(
        (4, margin_top + plot_height - 8),
        f"{low:.3g}",
        fill=(70, 77, 88),
        font=font,
    )
    span = max(high - low, 1e-12)
    for series_index, (label, raw, color) in enumerate(series):
        items = np.asarray(raw, dtype=np.float64)
        if not len(items):
            continue
        xs = np.linspace(margin_left, margin_left + plot_width, len(items))
        ys = margin_top + (1.0 - (items - low) / span) * plot_height
        coordinates = tuple((float(x), float(y)) for x, y in zip(xs, ys, strict=True))
        if len(coordinates) == 1:
            x, y = coordinates[0]
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        else:
            draw.line(coordinates, fill=color, width=2)
        for x, y in coordinates:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        legend_x = margin_left + 82 * series_index
        draw.text(
            (legend_x, height - 23),
            label,
            fill=color,
            font=font,
        )
    return image


def _rotation_deltas(observations: Sequence[GroundedObservation]) -> tuple[float, ...]:
    first = np.asarray(observations[0].pose.rotation, dtype=np.float64)
    result: list[float] = []
    for observation in observations:
        rotation = np.asarray(observation.pose.rotation, dtype=np.float64)
        cosine = np.clip((np.trace(rotation @ first.T) - 1.0) * 0.5, -1.0, 1.0)
        result.append(float(np.degrees(np.arccos(cosine))))
    return tuple(result)


def _summary_image(
    *,
    track_uid: str,
    shared_scale: float,
    observations: Sequence[GroundedObservation],
    objective_history: Sequence[float],
    converged: bool,
    iterations: int,
) -> Image.Image:
    candidates = _line_chart(
        (
            (
                "candidate k",
                [item.selected_candidate_index for item in observations],
                _CHART_COLORS[0],
            ),
        )
    )
    translations = np.asarray(
        [item.pose.translation for item in observations],
        dtype=np.float64,
    )
    translation = _line_chart(
        tuple(
            (axis, translations[:, index].tolist(), color)
            for index, (axis, color) in enumerate(
                zip(("x", "y", "z"), _CHART_COLORS, strict=True)
            )
        )
    )
    rotation = _line_chart(
        (("angle deg", _rotation_deltas(observations), _CHART_COLORS[1]),)
    )
    objective = _line_chart(
        (("objective", objective_history, _CHART_COLORS[2]),)
    )
    charts = labeled_grid(
        (
            ("State-conditioned candidate assignments", candidates),
            ("Pose translation over time", translation),
            ("Rotation from first pose", rotation),
            ("Joint objective by iteration", objective),
        ),
        panel_width=280,
    )
    header_height = 44
    result = Image.new(
        "RGB",
        (charts.width, charts.height + header_height),
        (255, 255, 255),
    )
    result.paste(charts, (0, header_height))
    draw = ImageDraw.Draw(result)
    draw.text(
        (8, 10),
        (
            f"{track_uid}  |  shared scale={shared_scale:.6g}  |  "
            f"observations={len(observations)}  |  iterations={iterations}  |  "
            f"converged={str(converged).lower()}"
        ),
        fill=(27, 40, 56),
        font=ImageFont.load_default(),
    )
    return result


def render_joint_grounding(
    source: VisualizationSource,
    output_root: Path,
    *,
    frame_ids: Collection[str] | None = None,
    track_uids: Collection[str] | None = None,
) -> tuple[tuple[ImageRecord, ...], tuple[GroundingRecord, ...], int]:
    """Render selected candidates and the optimized persistent track state."""

    selected_frames = set(frame_ids) if frame_ids is not None else None
    selected_tracks = set(track_uids) if track_uids is not None else None
    hypothesis_by_digest = {
        item.hypothesis_sha256: item for item in source.hypotheses
    }
    images: list[ImageRecord] = []
    records: list[GroundingRecord] = []
    rendered_observations = 0

    for track in source.grounded_tracks:
        if selected_tracks is not None and track.track_uid not in selected_tracks:
            continue
        observations = tuple(
            item
            for item in track.trajectory.observations
            if selected_frames is None or item.frame_id in selected_frames
        )
        if not observations:
            continue
        panels: list[tuple[str, Image.Image, bool | None]] = []
        for index in _sample_indices(len(observations), 8):
            observation = observations[index]
            hypothesis = hypothesis_by_digest.get(observation.hypothesis_sha256)
            if hypothesis is None:
                raise ValueError(
                    f"grounding selects unknown hypothesis for {track.track_uid}"
                )
            pair = source.loader.contract(
                hypothesis.pair_match_payload,
                PairMatchPayload,
            )
            rendering = source.loader.image(pair.request.rendering_image)
            panels.append(
                (
                    (
                        f"{observation.frame_id}  "
                        f"k={observation.selected_candidate_index}  "
                        f"inliers={observation.inlier_count}/"
                        f"{observation.support_count}  "
                        f"res={observation.residual:.3g}"
                    ),
                    rendering,
                    True,
                )
            )
        candidate_sheet = contact_sheet(tuple(panels), width=210)
        base = f"grounding/{track.track_uid}"
        images.append(
            save_image(
                output_root,
                f"{base}/selected_candidates.png",
                candidate_sheet,
                kind="grounding_selected_candidates",
                track_uid=track.track_uid,
            )
        )
        summary = _summary_image(
            track_uid=track.track_uid,
            shared_scale=track.shared_scale,
            observations=observations,
            objective_history=track.diagnostics.objective_history,
            converged=track.diagnostics.converged,
            iterations=track.diagnostics.iterations,
        )
        images.append(
            save_image(
                output_root,
                f"{base}/track_state.png",
                summary,
                kind="track_level_joint_grounding",
                track_uid=track.track_uid,
            )
        )
        records.append(
            GroundingRecord(
                track_uid=track.track_uid,
                shared_scale=track.shared_scale,
                observation_count=len(observations),
                selected_candidate_indices=tuple(
                    item.selected_candidate_index for item in observations
                ),
                converged=track.diagnostics.converged,
                iterations=track.diagnostics.iterations,
                objective_history=track.diagnostics.objective_history,
            )
        )
        rendered_observations += len(observations)
    return tuple(images), tuple(records), rendered_observations
