"""In-memory candidate-render values with explicit canonical lookup."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts.pixels import PixelGridMetadata


@dataclass(frozen=True, slots=True)
class PoseSeed:
    """Scale-free scene pose used only to initialize candidate rendering."""

    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=np.float64).copy()
        translation = np.asarray(self.translation, dtype=np.float64).reshape(-1).copy()
        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("pose seed requires 3x3 rotation and translation")
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            raise ValueError("pose seed must be finite")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0.0):
            raise ValueError("pose seed rotation must be orthonormal")
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)


@dataclass(frozen=True, slots=True)
class RenderPlacement:
    """Pose plus a temporary scale used only for correspondence rendering."""

    render_scale_seed: float
    pose: PoseSeed

    def __post_init__(self) -> None:
        if not np.isfinite(self.render_scale_seed) or self.render_scale_seed <= 0.0:
            raise ValueError("render_scale_seed must be finite and positive")
        if not isinstance(self.pose, PoseSeed):
            raise TypeError("render placement pose must be a PoseSeed")

    def as_coarse_placement(self) -> CoarsePlacement:
        """Adapt to the legacy renderer without changing persisted semantics."""

        return CoarsePlacement(
            scale=float(self.render_scale_seed),
            rotation=self.pose.rotation,
            translation=self.pose.translation,
        )


@dataclass(frozen=True, slots=True)
class CoarsePlacement:
    scale: float
    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=np.float64).copy()
        translation = np.asarray(self.translation, dtype=np.float64).reshape(-1).copy()
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("coarse placement scale must be finite and positive")
        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("coarse placement requires 3x3 rotation and translation")
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            raise ValueError("coarse placement must be finite")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0.0):
            raise ValueError("coarse placement rotation must be orthonormal")
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)


@dataclass(frozen=True, slots=True)
class CandidateRender:
    candidate_index: int
    yaw_degrees: float
    image: NDArray[np.uint8]
    validity: NDArray[np.bool_]
    point_index: NDArray[np.int32]
    canonical_points: NDArray[np.float64]
    pixel_grid: PixelGridMetadata
    placement: CoarsePlacement

    def __post_init__(self) -> None:
        image = np.asarray(self.image, dtype=np.uint8).copy()
        validity = np.asarray(self.validity, dtype=np.bool_).copy()
        point_index = np.asarray(self.point_index, dtype=np.int32).copy()
        canonical = np.asarray(self.canonical_points, dtype=np.float64).copy()
        if self.candidate_index < 0 or not np.isfinite(self.yaw_degrees):
            raise ValueError("candidate identity must be non-negative and finite")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("candidate image must have shape [H, W, 3]")
        if validity.shape != image.shape[:2] or point_index.shape != image.shape[:2]:
            raise ValueError("render validity and point index must match image shape")
        if canonical.ndim != 2 or canonical.shape[1] != 3:
            raise ValueError("canonical lookup must have shape [N, 3]")
        valid_indices = point_index[point_index >= 0]
        if valid_indices.size and int(np.max(valid_indices)) >= len(canonical):
            raise ValueError("point-index buffer references missing canonical points")
        if tuple(reversed(image.shape[:2])) != self.pixel_grid.processed_resolution:
            raise ValueError("render image and pixel-grid resolution disagree")
        image.setflags(write=False)
        validity.setflags(write=False)
        point_index.setflags(write=False)
        canonical.setflags(write=False)
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "validity", validity)
        object.__setattr__(self, "point_index", point_index)
        object.__setattr__(self, "canonical_points", canonical)
