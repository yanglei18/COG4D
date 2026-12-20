"""Dependency-light, deterministic drawing primitives for COG4D diagnostics."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from cog4d.contracts import (
    PixelCenterConvention,
    PixelIndexConvention,
    PixelMatch,
)

Color = tuple[int, int, int]

FOREGROUND_COLOR: Color = (235, 126, 42)
OBSERVED_ENVIRONMENT_COLOR: Color = (156, 164, 174)
EXCLUDED_COLOR: Color = (244, 193, 56)
INVALID_COLOR: Color = (28, 32, 39)

_TRACK_COLORS: tuple[Color, ...] = (
    (18, 166, 166),
    (124, 88, 214),
    (220, 68, 116),
    (64, 152, 80),
    (225, 151, 38),
    (45, 113, 210),
)


def stable_track_color(track_uid: str) -> Color:
    digest = hashlib.sha256(track_uid.encode("utf-8")).digest()
    return _TRACK_COLORS[int.from_bytes(digest[:2], "big") % len(_TRACK_COLORS)]


def _boolean_mask(value: NDArray[np.generic], name: str) -> NDArray[np.bool_]:
    array = np.asarray(value)
    if array.dtype != np.dtype(np.bool_) or array.ndim != 2:
        raise ValueError(f"{name} must be a boolean [H, W] mask")
    return np.asarray(array, dtype=np.bool_)


def render_partition(
    foreground: NDArray[np.generic],
    environment: NDArray[np.generic],
    excluded: NDArray[np.generic],
    invalid: NDArray[np.generic],
) -> NDArray[np.uint8]:
    """Render and validate the four-way decomposition partition exactly."""

    masks = tuple(
        _boolean_mask(value, name)
        for value, name in (
            (foreground, "foreground"),
            (environment, "environment"),
            (excluded, "excluded"),
            (invalid, "invalid"),
        )
    )
    if len({mask.shape for mask in masks}) != 1:
        raise ValueError("partition masks must have the same shape")
    membership = sum(mask.astype(np.uint8) for mask in masks)
    if not np.all(membership == 1):
        raise ValueError("partition masks must be disjoint and exhaustive")
    result = np.empty((*masks[0].shape, 3), dtype=np.uint8)
    for mask, color in zip(
        masks,
        (
            FOREGROUND_COLOR,
            OBSERVED_ENVIRONMENT_COLOR,
            EXCLUDED_COLOR,
            INVALID_COLOR,
        ),
        strict=True,
    ):
        result[mask] = color
    return result


def render_confidence(
    confidence: NDArray[np.generic],
    validity: NDArray[np.generic],
) -> NDArray[np.uint8]:
    values = np.asarray(confidence, dtype=np.float32)
    valid = _boolean_mask(validity, "validity")
    if values.shape != valid.shape or not np.isfinite(values).all():
        raise ValueError("confidence and validity must be finite with equal shape")
    clipped = np.clip(values, 0.0, 1.0)
    low = np.array((38, 65, 150), dtype=np.float32)
    middle = np.array((34, 190, 176), dtype=np.float32)
    high = np.array((250, 207, 50), dtype=np.float32)
    first = clipped <= 0.5
    blend = np.where(first, clipped * 2.0, (clipped - 0.5) * 2.0)[..., None]
    start = np.where(first[..., None], low, middle)
    end = np.where(first[..., None], middle, high)
    result = np.asarray(np.rint(start * (1.0 - blend) + end * blend), dtype=np.uint8)
    result[~valid] = INVALID_COLOR
    return result


def overlay_masks(
    rgb: Image.Image,
    masks: Sequence[tuple[NDArray[np.generic], Color]],
    *,
    alpha: float = 0.48,
) -> Image.Image:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    base = np.asarray(rgb.convert("RGB"), dtype=np.float32).copy()
    for raw_mask, color in masks:
        mask = _boolean_mask(raw_mask, "track mask")
        if mask.shape != base.shape[:2]:
            raise ValueError("track mask must match the RGB image")
        base[mask] = base[mask] * (1.0 - alpha) + np.asarray(color) * alpha
    return Image.fromarray(np.asarray(np.rint(base), dtype=np.uint8), mode="RGB")


def draw_prompts(
    rgb: Image.Image,
    *,
    boxes: Sequence[tuple[float, float, float, float]] = (),
    points: Sequence[tuple[float, float, int]] = (),
) -> Image.Image:
    result = rgb.copy().convert("RGB")
    draw = ImageDraw.Draw(result)
    for box in boxes:
        draw.rectangle(
            tuple(round(item) for item in box), outline=(230, 47, 47), width=3
        )
    for x, y, label in points:
        color = (35, 190, 78) if label == 1 else (230, 47, 47)
        radius = 5
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=(255, 255, 255),
            width=1,
        )
    return result


def labeled_grid(
    panels: Sequence[tuple[str, Image.Image]],
    *,
    panel_width: int = 320,
    gap: int = 12,
    title_height: int = 30,
) -> Image.Image:
    if not panels:
        raise ValueError("at least one panel is required")
    font = ImageFont.load_default()
    resized: list[tuple[str, Image.Image]] = []
    heights: list[int] = []
    for title, panel in panels:
        ratio = panel_width / panel.width
        height = max(1, round(panel.height * ratio))
        value = panel.convert("RGB").resize(
            (panel_width, height),
            Image.Resampling.BILINEAR,
        )
        resized.append((title, value))
        heights.append(height)
    canvas = Image.new(
        "RGB",
        (
            panel_width * len(resized) + gap * (len(resized) - 1),
            max(heights) + title_height,
        ),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(canvas)
    for index, (title, panel) in enumerate(resized):
        x = index * (panel_width + gap)
        canvas.paste(panel, (x, title_height))
        draw.text((x + 4, 8), title, fill=(28, 36, 48), font=font)
    return canvas


def select_matches(
    matches: Sequence[PixelMatch],
    *,
    max_matches: int,
) -> tuple[PixelMatch, ...]:
    if max_matches <= 0:
        raise ValueError("max_matches must be positive")
    indexed = list(enumerate(matches))
    selected = sorted(indexed, key=lambda item: (-item[1].confidence, item[0]))[
        :max_matches
    ]
    return tuple(match for _, match in sorted(selected, key=lambda item: item[0]))


def _pixel_xy(
    pixel: tuple[float, float],
    index_convention: PixelIndexConvention,
    center_convention: PixelCenterConvention,
) -> tuple[int, int]:
    first, second = pixel
    if index_convention is PixelIndexConvention.ZERO_BASED_YX:
        first, second = second, first
    center_offset = (
        0.5 if center_convention is PixelCenterConvention.HALF_INTEGER else 0.0
    )

    def raster_index(coordinate: float) -> int:
        # PixelMatch coordinates describe pixel centers.  Convert the center
        # coordinate to a zero-based raster index before choosing the nearest
        # pixel; ``floor(x + 0.5)`` also avoids Python's banker's rounding.
        return int(np.floor(coordinate - center_offset + 0.5))

    return raster_index(first), raster_index(second)


def _confidence_color(confidence: float) -> Color:
    value = float(np.clip(confidence, 0.0, 1.0))
    start = np.asarray((224, 68, 80), dtype=np.float32)
    end = np.asarray((24, 181, 166), dtype=np.float32)
    return tuple(int(item) for item in np.rint(start * (1.0 - value) + end * value))  # type: ignore[return-value]


def draw_match_panel(
    observation: Image.Image,
    rendering: Image.Image,
    matches: Sequence[PixelMatch],
    *,
    observation_convention: PixelIndexConvention,
    rendering_convention: PixelIndexConvention,
    observation_center_convention: PixelCenterConvention,
    rendering_center_convention: PixelCenterConvention,
    max_matches: int,
    gap: int = 28,
    endpoint_radius: int = 2,
) -> Image.Image:
    left = observation.convert("RGB")
    right = rendering.convert("RGB")
    height = max(left.height, right.height)
    result = Image.new("RGB", (left.width + gap + right.width, height), (250, 250, 250))
    result.paste(left, (0, 0))
    result.paste(right, (left.width + gap, 0))
    draw = ImageDraw.Draw(result)
    for match in select_matches(matches, max_matches=max_matches):
        x0, y0 = _pixel_xy(
            match.observation_pixel,
            observation_convention,
            observation_center_convention,
        )
        x1, y1 = _pixel_xy(
            match.rendering_pixel,
            rendering_convention,
            rendering_center_convention,
        )
        x1 += left.width + gap
        color = _confidence_color(match.confidence)
        draw.line((x0, y0, x1, y1), fill=color, width=1)
        for x, y in ((x0, y0), (x1, y1)):
            if endpoint_radius == 0:
                draw.point((x, y), fill=color)
            else:
                radius = endpoint_radius
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=color
                )
    return result


def contact_sheet(
    panels: Sequence[tuple[str, Image.Image, bool | None]],
    *,
    width: int = 300,
    gap: int = 12,
) -> Image.Image:
    if not panels:
        raise ValueError("candidate grid requires at least one panel")
    rows: list[Image.Image] = []
    for title, panel, selected in panels:
        ratio = width / panel.width
        image = panel.resize(
            (width, max(1, round(panel.height * ratio))), Image.Resampling.BILINEAR
        )
        row = Image.new("RGB", (width + 8, image.height + 30), (255, 255, 255))
        row.paste(image, (4, 26))
        draw = ImageDraw.Draw(row)
        draw.text((7, 7), title, fill=(24, 34, 45), font=ImageFont.load_default())
        border = (
            (38, 170, 88)
            if selected
            else ((170, 174, 182) if selected is False else (215, 169, 40))
        )
        draw.rectangle((1, 1, row.width - 2, row.height - 2), outline=border, width=3)
        rows.append(row)
    canvas = Image.new(
        "RGB",
        (
            sum(row.width for row in rows) + gap * (len(rows) - 1),
            max(row.height for row in rows),
        ),
        (255, 255, 255),
    )
    x = 0
    for row in rows:
        canvas.paste(row, (x, 0))
        x += row.width + gap
    return canvas
