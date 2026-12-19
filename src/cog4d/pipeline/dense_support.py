"""Load only the prediction camera's saved pointmaps and foreground masks."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import (
    CanonicalMeshRecord,
    GeometryManifest,
    ObjectTrackRecord,
)
from cog4d.evaluation.geometry import sample_mesh_surface, stable_seed
from cog4d.grounding.models import HypothesisData
from cog4d.grounding.optimizer import DenseSupport
from cog4d.grounding.visible_track import VisibleFrame, unmatched_points
from cog4d.io.mesh import read_ascii_mesh_ply
from cog4d.visualization.artifacts import ArtifactLoader, VisualizationSourceError


def make_dense_support(
    root: Path,
    geometry: GeometryManifest,
    track: ObjectTrackRecord,
    mesh: CanonicalMeshRecord,
    hypotheses: tuple[HypothesisData, ...],
    seed: int,
    *,
    use_geometry_seed: bool = False,
    retain: dict[int, VisibleFrame] | None = None,
) -> DenseSupport:
    """Defer I/O until a supported, converged track needs a dense fit."""
    loader = ArtifactLoader(root)
    observations = {o.frame_index: o for o in track.observations}
    groups: dict[int, list[HypothesisData]] = defaultdict(list)
    for h in hypotheses:
        if h.track_uid != track.track_uid or h.sequence_id != geometry.sequence_id:
            raise ValueError("inconsistent dense support sequence or track")
        groups[h.frame_index].append(h)

    # Track UIDs include query and camera identifiers. Keep historical profiles
    # reproducible, but bind new dense samples to the actual mesh content.
    sample_key = mesh.artifact.sha256 if use_geometry_seed else track.track_uid

    def load(
        indices: tuple[int, ...], scale: float
    ) -> tuple[NDArray[np.float64], dict[int, VisibleFrame]]:
        frames = {}
        try:
            vertices, faces, _ = read_ascii_mesh_ply(loader.path(mesh.artifact))
            surface = sample_mesh_surface(
                vertices, faces, 8192, stable_seed(seed, sample_key)
            )
            for i in indices:
                obs = observations[i]
                cam = geometry.frames[i]
                batch = tuple(groups[i])
                if (
                    not batch
                    or cam.frame_id != obs.frame_id
                    or any(h.frame_id != obs.frame_id for h in batch)
                ):
                    raise RuntimeError("inconsistent dense support frame")
                if obs.owned_mask is None:
                    continue
                mask = loader.array(obs.owned_mask)
                xyz = loader.array(cam.local_raw)
                if mask.dtype != np.bool_ or mask.shape != xyz.shape[:2]:
                    raise RuntimeError("expected owned boolean mask on pointmap grid")
                transform = np.asarray(cam.t_world_from_camera, dtype=float)
                key = stable_seed(seed, f"{sample_key}:{i}")
                points = unmatched_points(xyz[mask], transform, batch, scale, seed=key)
                frames[i] = VisibleFrame(points.astype(float), transform, batch, key)
        except (VisualizationSourceError, ValueError) as error:
            raise RuntimeError(f"invalid dense support artifact: {error}") from error
        if retain is not None:
            retain.update(frames)
        return surface, frames

    return load
