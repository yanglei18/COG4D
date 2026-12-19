"""Optional shape correction for stationary cameras using input silhouettes and RGB."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from cog4d.completion.consensus import Points
from cog4d.completion.edge_width import measure_end_face, refine_thickness, thin_surface
from cog4d.completion.silhouette_box import (
    BoxShape,
    BoxView,
    box_shape,
    contour_support,
    refine_box_ratios,
)
from cog4d.grounding.models import PoseState


@dataclass(frozen=True)
class Outline:
    """Observed pixel coordinates and the pixel-center ray matrix."""

    contour: Points
    pixel_rays: Points
    image_size: tuple[int, int]


@dataclass(frozen=True)
class Correction:
    method: Literal["silhouette", "edge"]
    vertices: Points


def supported_box(
    samples: Points,
    outlines: Mapping[int, Outline],
    completion_frames: Collection[int],
) -> tuple[BoxShape, dict[int, Points]] | None:
    """Check cuboid geometry and usable outlines before requesting independent poses."""
    if len(outlines) < 24:
        return None
    shape = box_shape(samples)
    if shape is None:
        return None
    supports = {}
    for i, view in outlines.items():
        if i < 0:
            raise ValueError("Invalid observation index")
        if i in completion_frames:
            continue
        support = contour_support(view.contour, view.pixel_rays, view.image_size)
        if support is not None:
            supports[i] = support
    return (shape, supports) if len(supports) >= 24 else None


def correct_shape(
    vertices: Points,
    samples: Points,
    *,
    normal: Points,
    outlines: Mapping[int, Outline],
    poses: Mapping[int, PoseState],
    completion_frames: Collection[int],
    load_rgb: Callable[[int], NDArray[np.uint8]] | None = None,
) -> Correction | None:
    """Use held-out silhouettes first, then visible RGB edges for thin objects.

    Vertices and samples use mesh units. Poses are camera-from-object, with
    translation divided by the corresponding similarity scale. Supply the
    support-plane normal in camera coordinates. None retains the original mesh.
    """
    eligible = supported_box(samples, outlines, completion_frames)
    if eligible is None:
        return None
    shape, supports = eligible
    views: dict[int, BoxView] = {}
    for i in sorted(supports.keys() & poses.keys()):
        pose = poses[i]
        views[i] = BoxView(
            pose.rotation @ shape.axes,
            pose.rotation @ shape.center + pose.translation,
            supports[i],
        )
    if len(views) < 24:
        return None
    factors = refine_box_ratios(shape.size, normal, views)
    if factors is not None:
        return Correction("silhouette", shape.deform(vertices, factors))
    if load_rgb is None:
        return None
    thin = thin_surface(samples)
    if thin is None:
        return None
    widths = {}
    for i, view in views.items():
        outline = outlines[i]
        image = load_rgb(i)
        if image.shape[:2] != outline.image_size[::-1]:
            raise ValueError("Expected RGB and outline on the same grid")
        measured = measure_end_face(
            image,
            outline.contour,
            outline.pixel_rays,
            view.axes,
            view.center,
            thin.size,
        )
        if measured is not None:
            widths[i] = measured
    update = refine_thickness(vertices, thin, widths)
    return None if update is None else Correction("edge", update)
