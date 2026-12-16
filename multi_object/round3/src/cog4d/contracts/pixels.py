"""Pixel-grid lineage for image, mask, pointmap, and render coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral
from typing import cast

import numpy as np

from cog4d.contracts.serialization import (
    ContractError,
    JsonContract,
    validate_schema_version,
)
from cog4d.contracts.transforms import Matrix3

PIXEL_GRID_SCHEMA_VERSION = "cog4d_pixel_grid_v1"


class ResizePolicy(StrEnum):
    """How the source image was resized before downstream inference."""

    NONE = "none"
    STRETCH = "stretch"
    FIT = "fit_preserve_aspect"
    FILL = "fill_preserve_aspect"


class ResizeCoordinateConvention(StrEnum):
    """Sampling-coordinate rule used by the resize implementation."""

    ASYMMETRIC = "asymmetric"
    HALF_PIXEL = "half_pixel"
    ALIGN_CORNERS = "align_corners"


class CropPolicy(StrEnum):
    """How a crop was selected in the resized coordinate system."""

    NONE = "none"
    CENTER = "center"
    EXPLICIT = "explicit"


class PaddingPolicy(StrEnum):
    """How pixels outside the resized/cropped support were synthesized."""

    NONE = "none"
    CONSTANT = "constant"
    EDGE = "edge"
    REFLECT = "reflect"


class PixelCenterConvention(StrEnum):
    """Continuous coordinate assigned to the center of the first pixel."""

    INTEGER = "integer_centers"
    HALF_INTEGER = "half_integer_centers"


class PixelIndexConvention(StrEnum):
    """Ordering and origin of integer pixel indices."""

    ZERO_BASED_XY = "zero_based_xy"
    ZERO_BASED_YX = "zero_based_yx"


def _canonical_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer")
    return int(value)


def _canonical_resolution(value: tuple[int, int], name: str) -> tuple[int, int]:
    if not isinstance(value, tuple | list):
        raise ContractError(f"{name} must be positive (width, height)")
    result = tuple(_canonical_int(item, name) for item in value)
    if len(result) != 2 or any(item <= 0 for item in result):
        raise ContractError(f"{name} must be positive (width, height)")
    return result


def _canonical_nonnegative_quad(
    value: tuple[int, int, int, int], name: str
) -> tuple[int, int, int, int]:
    if not isinstance(value, tuple | list):
        raise ContractError(f"{name} must contain four non-negative integers")
    result = tuple(_canonical_int(item, name) for item in value)
    if len(result) != 4 or any(item < 0 for item in result):
        raise ContractError(f"{name} must contain four non-negative integers")
    return result


def _canonical_crop_box(
    value: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    box = _canonical_nonnegative_quad(value, "crop_box_xyxy")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ContractError("crop_box_xyxy must have positive area")
    return box


def _canonical_pixel_transform(value: object) -> Matrix3:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ContractError("source_to_processed must be a numeric matrix") from error
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ContractError("source_to_processed must be a finite 3x3 matrix")
    if not np.allclose(matrix[2], (0.0, 0.0, 1.0), atol=1e-6, rtol=0.0):
        raise ContractError("source_to_processed must be a 2D affine transform")
    if abs(float(np.linalg.det(matrix[:2, :2]))) <= 1e-12:
        raise ContractError("source_to_processed must be invertible")
    return cast(
        Matrix3,
        tuple(tuple(float(item) for item in row) for row in matrix),
    )


@dataclass(frozen=True, slots=True)
class PixelGridMetadata(JsonContract):
    """Exact mapping from source pixels to one processed pixel grid.

    Resolutions are always ``(width, height)``. ``crop_box_xyxy`` is expressed
    in the resized, pre-padding grid, while ``padding_ltrb`` records left, top,
    right, and bottom padding. The affine matrix remains the authoritative
    source-to-processed coordinate map and always multiplies ``(x, y, 1)``;
    ``pixel_index_convention`` only declares array/index tuple ordering.
    """

    source_resolution: tuple[int, int]
    resized_resolution: tuple[int, int]
    processed_resolution: tuple[int, int]
    source_to_processed: Matrix3
    resize_policy: ResizePolicy
    resize_coordinate_convention: ResizeCoordinateConvention
    crop_policy: CropPolicy
    padding_policy: PaddingPolicy
    pixel_center_convention: PixelCenterConvention
    pixel_index_convention: PixelIndexConvention
    crop_box_xyxy: tuple[int, int, int, int] | None = None
    padding_ltrb: tuple[int, int, int, int] = (0, 0, 0, 0)
    schema_version: str = PIXEL_GRID_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_schema_version(self.schema_version, PIXEL_GRID_SCHEMA_VERSION)
        object.__setattr__(
            self,
            "source_resolution",
            _canonical_resolution(self.source_resolution, "source_resolution"),
        )
        object.__setattr__(
            self,
            "resized_resolution",
            _canonical_resolution(self.resized_resolution, "resized_resolution"),
        )
        object.__setattr__(
            self,
            "processed_resolution",
            _canonical_resolution(self.processed_resolution, "processed_resolution"),
        )
        object.__setattr__(
            self,
            "source_to_processed",
            _canonical_pixel_transform(self.source_to_processed),
        )
        object.__setattr__(
            self, "crop_box_xyxy", _canonical_crop_box(self.crop_box_xyxy)
        )
        object.__setattr__(
            self,
            "padding_ltrb",
            _canonical_nonnegative_quad(self.padding_ltrb, "padding_ltrb"),
        )
        for name, enum_type in (
            ("resize_policy", ResizePolicy),
            ("resize_coordinate_convention", ResizeCoordinateConvention),
            ("crop_policy", CropPolicy),
            ("padding_policy", PaddingPolicy),
            ("pixel_center_convention", PixelCenterConvention),
            ("pixel_index_convention", PixelIndexConvention),
        ):
            try:
                object.__setattr__(self, name, enum_type(getattr(self, name)))
            except (TypeError, ValueError) as error:
                value = getattr(self, name)
                raise ContractError(f"unsupported {name}: {value!r}") from error

        if (self.crop_policy is CropPolicy.NONE) != (self.crop_box_xyxy is None):
            raise ContractError(
                "crop_box_xyxy must be absent exactly when crop_policy is none"
            )
        has_padding = any(self.padding_ltrb)
        if (self.padding_policy is PaddingPolicy.NONE) == has_padding:
            raise ContractError(
                "padding_ltrb must be zero exactly when padding_policy is none"
            )
        self._validate_policy_geometry()

    def _validate_policy_geometry(self) -> None:
        source_width, source_height = self.source_resolution
        resized_width, resized_height = self.resized_resolution
        if (
            self.resize_policy is ResizePolicy.NONE
            and self.resized_resolution != self.source_resolution
        ):
            raise ContractError(
                "resize_policy none requires source-sized resize output"
            )

        if self.crop_box_xyxy is None:
            crop_left = crop_top = 0
            crop_width, crop_height = self.resized_resolution
        else:
            crop_left, crop_top, crop_right, crop_bottom = self.crop_box_xyxy
            if crop_right > resized_width or crop_bottom > resized_height:
                raise ContractError("crop_box_xyxy must lie inside resized_resolution")
            crop_width = crop_right - crop_left
            crop_height = crop_bottom - crop_top
        pad_left, pad_top, pad_right, pad_bottom = self.padding_ltrb
        expected_processed = (
            crop_width + pad_left + pad_right,
            crop_height + pad_top + pad_bottom,
        )
        if self.processed_resolution != expected_processed:
            raise ContractError(
                "processed_resolution must equal cropped size plus padding"
            )

        matrix = np.asarray(self.source_to_processed, dtype=np.float64)
        if not np.allclose(matrix[:2, :2], np.diag(np.diag(matrix[:2, :2])), atol=1e-6):
            raise ContractError("resize/crop/padding transform cannot rotate or shear")
        scale_x, scale_y = float(matrix[0, 0]), float(matrix[1, 1])
        if scale_x <= 0.0 or scale_y <= 0.0:
            raise ContractError("pixel resize scales must be positive")
        align_corners = (
            self.resize_coordinate_convention
            is ResizeCoordinateConvention.ALIGN_CORNERS
        )
        source_extent_x = source_width - 1 if align_corners else source_width
        source_extent_y = source_height - 1 if align_corners else source_height
        resized_extent_x = resized_width - 1 if align_corners else resized_width
        resized_extent_y = resized_height - 1 if align_corners else resized_height
        if align_corners and (
            min(source_extent_x, source_extent_y, resized_extent_x, resized_extent_y)
            <= 0
        ):
            raise ContractError(
                "align_corners requires source and resized dimensions above one"
            )

        if self.resize_policy in {ResizePolicy.NONE, ResizePolicy.STRETCH}:
            expected_scale_x = resized_extent_x / source_extent_x
            expected_scale_y = resized_extent_y / source_extent_y
            if not np.isclose(scale_x, expected_scale_x, atol=1e-6, rtol=1e-6):
                raise ContractError(
                    "source_to_processed x scale contradicts resize sizes"
                )
            if not np.isclose(scale_y, expected_scale_y, atol=1e-6, rtol=1e-6):
                raise ContractError(
                    "source_to_processed y scale contradicts resize sizes"
                )
        else:
            if not np.isclose(scale_x, scale_y, atol=1e-6, rtol=1e-6):
                raise ContractError("aspect-preserving resize requires a uniform scale")
            if (
                abs(source_extent_x * scale_x - resized_extent_x) >= 1.0
                or abs(source_extent_y * scale_y - resized_extent_y) >= 1.0
            ):
                raise ContractError(
                    "aspect-preserving scale contradicts rounded resize sizes"
                )

        center = (
            0.5
            if self.pixel_center_convention is PixelCenterConvention.HALF_INTEGER
            else 0.0
        )
        if self.resize_coordinate_convention is ResizeCoordinateConvention.HALF_PIXEL:
            resize_offset_x = (0.5 - center) * (scale_x - 1.0)
            resize_offset_y = (0.5 - center) * (scale_y - 1.0)
        elif align_corners:
            resize_offset_x = center * (1.0 - scale_x)
            resize_offset_y = center * (1.0 - scale_y)
        else:
            resize_offset_x = resize_offset_y = 0.0
        expected_translation = (
            resize_offset_x + pad_left - crop_left,
            resize_offset_y + pad_top - crop_top,
        )
        if not np.allclose(matrix[:2, 2], expected_translation, atol=1e-6, rtol=0.0):
            raise ContractError(
                "source_to_processed translation contradicts crop/padding policy"
            )
