"""Cross-view rendering, matching support, and 3D correspondence lifting."""

from cog4d.correspondence.lifting import LiftedCorrespondences, lift_matches_to_3d
from cog4d.correspondence.models import (
    CandidateRender,
    CoarsePlacement,
    PoseSeed,
    RenderPlacement,
)
from cog4d.correspondence.placement import (
    completion_cue_to_scene_placement,
    render_scale_from_extents,
    sam3d_pose_to_scene_seed,
    translate_placement_between_partials,
)
from cog4d.correspondence.rendering import (
    CandidateRenderer,
    CandidateVisibilityError,
    build_candidate_renders,
    estimate_projection_dlt,
)

__all__ = [
    "CandidateRender",
    "CandidateRenderer",
    "CandidateVisibilityError",
    "CoarsePlacement",
    "LiftedCorrespondences",
    "PoseSeed",
    "RenderPlacement",
    "build_candidate_renders",
    "completion_cue_to_scene_placement",
    "estimate_projection_dlt",
    "lift_matches_to_3d",
    "render_scale_from_extents",
    "sam3d_pose_to_scene_seed",
    "translate_placement_between_partials",
]
