"""Canonical validation for affine, rigid, and rotational transforms."""

from __future__ import annotations

from typing import cast

import numpy as np

from cog4d.contracts.serialization import ContractError

Matrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
Matrix4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

IDENTITY_MATRIX_3: Matrix3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
IDENTITY_MATRIX_4: Matrix4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)

_ATOL = 1e-4


def _finite_matrix(value: object, shape: tuple[int, int], name: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{name} must be a numeric matrix") from error
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ContractError(f"{name} must be a finite {shape[0]}x{shape[1]} matrix")
    return matrix


def canonical_rotation_matrix3(value: object, name: str) -> Matrix3:
    """Return a finite SO(3) matrix within a float-friendly tolerance."""

    matrix = _finite_matrix(value, (3, 3), name)
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=_ATOL, rtol=0.0):
        raise ContractError(f"{name} must be orthonormal")
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=_ATOL, rtol=0.0):
        raise ContractError(f"{name} must have determinant +1")
    return cast(Matrix3, tuple(tuple(float(item) for item in row) for row in matrix))


def canonical_affine_matrix4(value: object, name: str) -> Matrix4:
    """Return an invertible affine transform; scale/reflection remain allowed."""

    matrix = _finite_matrix(value, (4, 4), name)
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=_ATOL, rtol=0.0):
        raise ContractError(f"{name} must have affine homogeneous last row")
    if int(np.linalg.matrix_rank(matrix[:3, :3])) != 3:
        raise ContractError(f"{name} must have an invertible linear component")
    return cast(Matrix4, tuple(tuple(float(item) for item in row) for row in matrix))


def canonical_rigid_matrix4(value: object, name: str) -> Matrix4:
    """Return an SE(3) transform with an orthonormal, proper rotation."""

    matrix = np.asarray(canonical_affine_matrix4(value, name), dtype=np.float64)
    canonical_rotation_matrix3(matrix[:3, :3], f"{name} rotation")
    return cast(Matrix4, tuple(tuple(float(item) for item in row) for row in matrix))
