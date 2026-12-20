"""Narrow interfaces for external model backends.

Backends own model-specific imports and translate their results into COG4D
contracts.  Keeping these interfaces structural lets the CPU-only core and
tests import without loading any external model repository.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from cog4d.contracts.completion import CanonicalObjectPayload, CompletionRequest
from cog4d.contracts.correspondence import PairMatchPayload, PairMatchRequest
from cog4d.contracts.geometry import GeometrySequence
from cog4d.contracts.pose_initialization import (
    PoseInitializationPayload,
    PoseInitializationRequest,
)
from cog4d.contracts.sequence import ObjectQueries, SequenceManifest
from cog4d.contracts.tracks import TrackSet


@runtime_checkable
class SceneGeometryBackend(Protocol):
    """Reconstruct ordered per-frame scene geometry."""

    def reconstruct(self, sequence: SequenceManifest) -> GeometrySequence:
        """Return geometry in exactly the sequence manifest order."""

        ...


@runtime_checkable
class VideoTrackerBackend(Protocol):
    """Propagate object queries over an ordered video sequence."""

    def track(
        self,
        sequence: SequenceManifest,
        queries: ObjectQueries,
    ) -> TrackSet:
        """Return stable tracks whose observations follow manifest order."""

        ...


@runtime_checkable
class ObjectCompletionBackend(Protocol):
    """Complete one selected object track in canonical coordinates."""

    def complete(self, request: CompletionRequest) -> CanonicalObjectPayload:
        """Return a canonical object payload for one logical request."""

        ...


@runtime_checkable
class ObjectPoseInitializerBackend(Protocol):
    """Estimate scale-free per-observation pose cues for a completed track."""

    def initialize_poses(
        self,
        request: PoseInitializationRequest,
    ) -> PoseInitializationPayload:
        """Return ordered camera-space pose outcomes for one track."""

        ...


@runtime_checkable
class DenseMatcherBackend(Protocol):
    """Estimate dense 2D correspondences for one observation/render pair."""

    def match(self, request: PairMatchRequest) -> PairMatchPayload:
        """Return matches in the two explicitly declared pixel grids."""

        ...


@runtime_checkable
class BatchDenseMatcherBackend(Protocol):
    """Estimate dense 2D correspondences for one ordered request batch."""

    def match_many(
        self, requests: tuple[PairMatchRequest, ...]
    ) -> tuple[PairMatchPayload, ...]:
        """Return one payload per request, preserving request order and identity."""

        ...
