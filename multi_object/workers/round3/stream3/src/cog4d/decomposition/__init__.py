"""Pure scene-decomposition algorithms."""

from cog4d.decomposition.mask_lifting import (
    LiftedCloud,
    RawOwnedClouds,
    lift_mask,
    lift_raw_and_owned_masks,
    valid_geometry_mask,
)
from cog4d.decomposition.mask_ownership import OwnershipResult, resolve_mask_ownership
from cog4d.decomposition.reference_selection import (
    BorderStatistics,
    CandidateEvaluation,
    ReferenceCandidateInput,
    ReferencePolicy,
    ReferenceSelection,
    ReferenceSelectionConfig,
    mask_border_statistics,
    select_reference,
)
from cog4d.decomposition.scene_partition import (
    DilationMetric,
    ScenePartition,
    assert_partition_invariant,
    build_scene_partition,
    dilate_mask,
)

__all__ = [
    "BorderStatistics",
    "CandidateEvaluation",
    "DilationMetric",
    "LiftedCloud",
    "OwnershipResult",
    "RawOwnedClouds",
    "ReferenceCandidateInput",
    "ReferencePolicy",
    "ReferenceSelection",
    "ReferenceSelectionConfig",
    "ScenePartition",
    "assert_partition_invariant",
    "build_scene_partition",
    "dilate_mask",
    "lift_mask",
    "lift_raw_and_owned_masks",
    "mask_border_statistics",
    "resolve_mask_ownership",
    "select_reference",
    "valid_geometry_mask",
]
