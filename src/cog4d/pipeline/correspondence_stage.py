"""Cross-view matching and object-to-scene 3D correspondence lifting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from cog4d.backends.base import BatchDenseMatcherBackend, DenseMatcherBackend
from cog4d.contracts import (
    CanonicalObjectRecord,
    CompletionManifest,
    CompletionStatus,
    CorrespondenceHypothesis,
    FileArtifact,
    GeometryFrame,
    GeometrySequence,
    ObjectTrack,
    ObservationStatus,
    PairMatchPayload,
    PairMatchRequest,
    PoseCueStatus,
    PoseInitializationManifest,
    Sam3DPoseCue,
    SequenceManifest,
    SimilarityTransform,
    TrackManifest,
    TrackObservation,
    TrackObservationRecord,
    TrackSet,
    json_sha256,
)
from cog4d.contracts.geometry import ArrayArtifact
from cog4d.contracts.pixels import PixelGridMetadata
from cog4d.correspondence import (
    CandidateRender,
    CandidateRenderer,
    CandidateVisibilityError,
    CoarsePlacement,
    PoseSeed,
    RenderPlacement,
    completion_cue_to_scene_placement,
    estimate_projection_dlt,
    lift_matches_to_3d,
    render_scale_from_extents,
    translate_placement_between_partials,
)
from cog4d.correspondence.depth_support import coherent_depth_support
from cog4d.full_config import FullCog4DConfig
from cog4d.grounding import HypothesisData
from cog4d.io import (
    array_artifact,
    json_contract_artifact,
    png_artifact,
    read_ascii_mesh_ply,
)
from cog4d.io.artifacts import atomic_write_json, load_npy, sha256_file

_InputT = TypeVar("_InputT")
_OutputT = TypeVar("_OutputT")


@dataclass(frozen=True, slots=True)
class HypothesisStageArtifact:
    """In-memory index over one fully materialized correspondence hypothesis."""

    track_id: int
    payload: PairMatchPayload
    payload_artifact: FileArtifact
    hypothesis: CorrespondenceHypothesis
    hypothesis_artifact: FileArtifact
    point_index_artifact: ArrayArtifact
    observation_pixels_artifact: ArrayArtifact
    rendering_pixels_artifact: ArrayArtifact
    pose_cue_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class CorrespondenceStageResult:
    hypotheses_by_track: dict[int, tuple[HypothesisData, ...]]
    artifacts: tuple[HypothesisStageArtifact, ...]
    matching_meshes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PendingPairMatch:
    """Materialized matcher request plus the in-memory values needed for lifting."""

    track_id: int
    timestamp_seconds: float
    observation_confidence: float
    source_mask: NDArray[np.bool_]
    scene_validity: NDArray[np.bool_]
    scene: GeometryFrame
    completed: CanonicalObjectRecord
    candidate_index: int
    pixel_grid: PixelGridMetadata
    canonical_points: NDArray[np.float64]
    request: PairMatchRequest
    prefix: str
    point_index_artifact: ArrayArtifact
    pose_cue_sha256: str | None


@dataclass(frozen=True, slots=True)
class _PersistedRenderLookup:
    candidate_index: int
    pixel_grid: PixelGridMetadata
    point_index: NDArray[np.int32]
    canonical_points: NDArray[np.float64]


def _ordered_parallel_map(
    items: tuple[_InputT, ...],
    *,
    worker_count: int,
    operation: Callable[[_InputT], _OutputT],
) -> tuple[_OutputT, ...]:
    """Apply an independent operation concurrently without changing order."""

    workers = min(worker_count, len(items))
    if workers <= 1:
        return tuple(operation(item) for item in items)
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="cog4d-observation-render",
    ) as executor:
        return tuple(executor.map(operation, items))


def _matching_masks(
    observation_mask: NDArray[np.bool_],
    support: NDArray[np.bool_],
    valid: NDArray[np.bool_],
    *,
    full_rgb_mask: bool,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return the appearance crop mask and the 3D endpoint validity mask."""

    if not full_rgb_mask:
        return support, valid
    # The matcher may see weak-depth pixels, including near the silhouette.
    # Keep exactly the old 3D domain, also for owned-only recovery and retries.
    return np.asarray(observation_mask, dtype=np.bool_), valid & support


def run_correspondence_stage(
    *,
    sequence: SequenceManifest,
    geometry: GeometrySequence,
    tracks: TrackSet,
    track_manifest: TrackManifest,
    completion: CompletionManifest,
    pose_initialization: PoseInitializationManifest | None = None,
    matcher: DenseMatcherBackend,
    config: FullCog4DConfig,
    output_root: Path,
) -> CorrespondenceStageResult:
    """Build and persist all candidate hypotheses for every completed track."""

    run_started = perf_counter()
    preparation_seconds = 0.0
    matching_seconds = 0.0
    lifting_seconds = 0.0
    observation_count = 0
    candidate_request_count = 0
    frames = {frame.frame_index: frame for frame in sequence.frames}
    geometry_by_index = {frame.frame_index: frame for frame in geometry.frames}
    geometry_by_id = {frame.frame_id: frame for frame in geometry.frames}
    objects = {
        item.track_id: item
        for item in completion.objects
        if item.status is CompletionStatus.SUCCESS and item.mesh is not None
    }
    accepted_by_uid = {
        item.track_uid: {
            (observation.frame_index, observation.frame_id)
            for observation in item.observations
            if observation.status is ObservationStatus.ACCEPTED
        }
        for item in track_manifest.tracks
    }
    depth_retry = config.foundation.pipeline.coherent_depth_retry
    support_records = {
        (track.track_uid, item.frame_index): item
        for track in track_manifest.tracks
        for item in track.observations
        if depth_retry
        or item.matching_support is not None
        or item.retry_support is not None
    }
    recovered_references = (
        {
            (decision.track_uid, row.frame_id): row
            for decision in track_manifest.reference_decisions
            for row in decision.candidates
            if row.accepted and row.reason_code == "matching_support_fallback"
        }
        if config.foundation.pipeline.reference_fallback
        else {}
    )
    retry_frames = {
        key for key, item in support_records.items() if item.retry_support is not None
    }
    retry_enabled = config.foundation.pipeline.retry_failed_matching or depth_retry
    batch_size = config.matching.options.get("observation_batch_size", 0)
    if type(batch_size) is not int or batch_size < 0:
        raise ValueError("observation_batch_size must be a nonnegative integer")
    retried: list[dict[str, object]] = []
    all_artifacts: list[HypothesisStageArtifact] = []
    by_track: dict[int, tuple[HypothesisData, ...]] = {}
    scene_confidence_threshold = _scene_confidence_threshold(config)
    use_pose_cues = (
        config.pose_initialization.source == "sam3d_stage1_per_observation"
    )
    pose_cues = _pose_cue_lookup(
        pose_initialization=pose_initialization,
        completion=completion,
        sequence_id=sequence.sequence_id,
        required=use_pose_cues,
    )
    for track in tracks.tracks:
        completed = objects.get(track.track_id)
        if completed is None or completed.mesh is None:
            continue
        preparation_started = perf_counter()
        mesh_path = _inside_root(output_root, completed.mesh.artifact.path)
        vertices, faces, colors = read_ascii_mesh_ply(mesh_path)
        initial_placement = (
            None
            if use_pose_cues
            else _completion_initial_placement(
                completion=completion,
                completed=completed,
                geometry_by_id=geometry_by_id,
                source=config.rendering.coarse_placement_source,
            )
        )
        recovered_mask = None
        if initial_placement is not None and completed.actual_reference_frame:
            reference = recovered_references.get(
                (track.track_uid, completed.actual_reference_frame)
            )
            if reference is not None:
                item = support_records.get((track.track_uid, reference.frame_index))
                if (
                    item is None
                    or item.matching_support is None
                    or item.owned_mask is None
                ):
                    raise ValueError("missing matching support for recovered reference")
                recovered_mask = _load_matching_support(
                    output_root,
                    item.matching_support,
                    _load_mask(output_root, item.owned_mask),
                )
                if np.count_nonzero(recovered_mask) != reference.valid_support:
                    raise ValueError("recovered reference support count mismatch")
        reference_partial = _reference_scene_partial(
            track=track,
            completed=completed,
            geometry_by_index=geometry_by_index,
            min_confidence=scene_confidence_threshold,
            required=initial_placement is not None,
            recovered_mask=recovered_mask,
            area_support=(
                (output_root, support_records, config.foundation.pipeline.min_support)
                if depth_retry
                and config.foundation.pipeline.reference_policy == "sam4d_compat"
                else None
            ),
        )
        renderer = CandidateRenderer.from_mesh(
            vertices=vertices,
            faces=faces,
            colors=colors,
            config=config.rendering,
            base_placement=initial_placement,
            up_axis_index=_up_axis_index(completed),
        )
        canonical_vertices = np.asarray(vertices, dtype=np.float64)
        depth_failures: dict[int, str] = {}

        def prepare_observation(
            observation: TrackObservation,
            *,
            retry: bool = False,
            placement_for_track: CoarsePlacement | None = initial_placement,
            reference_for_track: NDArray[np.float64] | None = reference_partial,
            renderer_for_track: CandidateRenderer = renderer,
            canonical_vertices_for_track: NDArray[np.float64] = canonical_vertices,
            track_id: int = track.track_id,
            track_uid: str = track.track_uid,
            completed_for_track: CanonicalObjectRecord = completed,
            failures: dict[int, str] = depth_failures,
        ) -> tuple[_PendingPairMatch, ...]:
            frame = frames[observation.frame_index]
            scene = geometry_by_index[observation.frame_index]
            valid = _scene_support_mask(
                scene,
                min_confidence=scene_confidence_threshold,
            )
            rgb_mask = np.asarray(observation.mask, dtype=np.bool_)
            source_mask = rgb_mask & valid
            record = support_records.get((track_uid, observation.frame_index))
            recovery = None
            if retry and depth_retry:
                masks = _depth_retry_masks(
                    output_root,
                    record,
                    observation,
                    scene,
                    min_support=config.foundation.pipeline.min_support,
                )
                if masks is None:
                    failures[observation.frame_index] = "insufficient_owned_depth"
                    return ()
                if reference_for_track is None:
                    failures[observation.frame_index] = "no_reference_support"
                    return ()
                rgb_mask, source_mask = masks
                valid = valid | source_mask
            elif record is not None:
                recovery = record.retry_support if retry else record.matching_support
            if retry and not depth_retry and recovery is None:
                return ()
            if recovery is not None:
                recovered = _load_matching_support(
                    output_root, recovery, observation.mask
                )
                if retry and record is not None and recovery != record.owned_mask:
                    assert record.owned_mask is not None
                    owned_path = _inside_root(output_root, record.owned_mask.path)
                    if sha256_file(owned_path) != record.owned_mask.sha256:
                        raise ValueError("owned mask hash mismatch")
                    if np.any(recovered & ~load_npy(owned_path)):
                        raise ValueError("retry support exceeds the owned mask")
                valid = valid | recovered
                source_mask = recovered
            scene_partial = scene.world_points[source_mask]
            if len(scene_partial) < 3:
                return ()
            pose_cue_sha256 = None
            observation_placement: CoarsePlacement | None
            if use_pose_cues:
                cue = pose_cues.get(
                    (track_id, observation.frame_index, observation.frame_id)
                )
                if cue is None or cue.status is not PoseCueStatus.SUCCESS:
                    return ()
                if cue.rotation_scene is None or cue.translation_scene is None:
                    raise RuntimeError("successful pose cue lost its scene pose")
                render_placement = RenderPlacement(
                    render_scale_seed=render_scale_from_extents(
                        canonical_points=canonical_vertices_for_track,
                        foreground_points=scene_partial,
                    ),
                    pose=PoseSeed(
                        rotation=np.asarray(cue.rotation_scene, dtype=np.float64),
                        translation=np.asarray(cue.translation_scene, dtype=np.float64),
                    ),
                )
                observation_placement = render_placement.as_coarse_placement()
                pose_cue_sha256 = json_sha256(cue)
            else:
                observation_placement = (
                    None
                    if placement_for_track is None or reference_for_track is None
                    else translate_placement_between_partials(
                        placement_for_track,
                        reference_partial=reference_for_track,
                        current_partial=scene_partial,
                    )
                )
            projection = estimate_projection_dlt(scene.world_points, valid)
            appearance, lift_validity = _matching_masks(
                rgb_mask,
                source_mask,
                valid,
                full_rgb_mask=(retry and depth_retry)
                or config.matching.options.get("full_rgb_mask") is True,
            )
            try:
                candidates = renderer_for_track.render(
                    scene_partial=scene_partial,
                    source_mask=appearance,
                    projection=projection,
                    initial_placement=observation_placement,
                )
            except CandidateVisibilityError:
                if retry and depth_retry:
                    failures[observation.frame_index] = "render_failure"
                return ()
            rgb = _read_rgb(frame.rgb_path, expected_shape=source_mask.shape)
            return tuple(
                _materialize_pair_match(
                    sequence_id=sequence.sequence_id,
                    track_id=track_id,
                    track_uid=track_uid,
                    frame_id=frame.frame_id,
                    frame_index=frame.frame_index,
                    timestamp_seconds=(
                        float(frame.timestamp)
                        if frame.timestamp is not None
                        else float(frame.frame_index)
                    ),
                    observation_confidence=max(float(observation.score), 1e-12),
                    rgb=rgb,
                    source_mask=appearance,
                    scene_validity=lift_validity,
                    scene=scene,
                    completed=completed_for_track,
                    candidate=candidate,
                    # Every view indexes the same immutable, sampled mesh.
                    canonical_points=renderer_for_track.canonical_points,
                    placement_source=(
                        "sam3d_stage1_pose_extent_render_seed_v1"
                        if use_pose_cues
                        else (
                            "completion_reference_delta_recenter_v1"
                            if observation_placement is not None
                            else "legacy_extent_center_v1"
                        )
                    ),
                    pose_cue_sha256=pose_cue_sha256,
                    retry=retry,
                    output_root=output_root,
                )
                for candidate in candidates
            )

        accepted_observations = tuple(
            observation
            for observation in track.observations
            if (
                observation.frame_index,
                frames[observation.frame_index].frame_id,
            )
            in accepted_by_uid.get(track.track_uid, set())
        )
        hypotheses: list[HypothesisData] = []
        requested: set[int] = set()
        # A depth-only observation failed the original support gate. It is
        # eligible for exactly one retry and has no first-pass request.
        batch = tuple(
            obs
            for obs in accepted_observations
            if not depth_retry or (track.track_uid, obs.frame_index) not in retry_frames
        )
        active_reference = reference_partial
        for retry in (False, True) if retry_enabled else (False,):
            if retry:
                preparation_started = perf_counter()
                supported = {h.frame_index for h in hypotheses}
                batch = tuple(
                    obs
                    for obs in accepted_observations
                    if obs.frame_index not in supported
                    and (
                        depth_retry
                        or (track.track_uid, obs.frame_index) in retry_frames
                    )
                )
                if not batch:
                    break
                if depth_retry:
                    if initial_placement is None:
                        raise ValueError("depth retry requires a completion placement")
                    ref = next(
                        obs
                        for obs in track.observations
                        if obs.frame_id == completed.actual_reference_frame
                    )
                    ref_scene = geometry_by_index[ref.frame_index]
                    masks = _depth_retry_masks(
                        output_root,
                        support_records.get((track.track_uid, ref.frame_index)),
                        ref,
                        ref_scene,
                        min_support=config.foundation.pipeline.min_support,
                    )
                    active_reference = (
                        None
                        if masks is None
                        else np.asarray(
                            ref_scene.world_points[masks[1]], dtype=np.float64
                        )
                    )
            step = batch_size or max(len(batch), 1)
            for start in range(0, len(batch), step):
                if start:
                    preparation_started = perf_counter()
                window = batch[start : start + step]
                observation_batches = _ordered_parallel_map(
                    window,
                    worker_count=config.rendering.observation_render_workers,
                    operation=partial(
                        prepare_observation,
                        retry=retry,
                        reference_for_track=active_reference,
                    ),
                )
                pending_matches = [p for group in observation_batches for p in group]
                requests = tuple(p.request for p in pending_matches)
                requested.update(req.frame_index for req in requests)
                candidate_request_count += len(requests)
                preparation_seconds += perf_counter() - preparation_started
                matching_started = perf_counter()
                payloads = _match_requests(matcher, requests)
                matching_seconds += perf_counter() - matching_started
                lifting_started = perf_counter()
                for pending, payload in zip(pending_matches, payloads, strict=True):
                    stage_artifact, hypothesis_data = _lift_and_persist(
                        pending=pending,
                        payload=payload,
                        min_correspondences=config.grounding.min_correspondences,
                        output_root=output_root,
                    )
                    if stage_artifact is None or hypothesis_data is None:
                        continue
                    all_artifacts.append(stage_artifact)
                    hypotheses.append(hypothesis_data)
                if retry:
                    counts = Counter(h.frame_index for h in hypotheses)
                    for obs, group in zip(window, observation_batches, strict=True):
                        row: dict[str, object] = {
                            "track_uid": track.track_uid,
                            "frame_index": obs.frame_index,
                            "candidate_requests": len(group),
                            "accepted_hypotheses": counts[obs.frame_index],
                        }
                        if depth_retry:
                            row["strategy"] = "coherent_depth_retry"
                            row["depth_only"] = (
                                track.track_uid,
                                obs.frame_index,
                            ) in retry_frames
                            row["reason"] = (
                                None
                                if counts[obs.frame_index]
                                else depth_failures.get(
                                    obs.frame_index, "insufficient_support"
                                )
                            )
                        retried.append(row)
                lifting_seconds += perf_counter() - lifting_started
                del pending_matches, observation_batches, payloads, requests
        observation_count += len(requested)
        if hypotheses:
            if retry_enabled:
                hypotheses.sort(key=lambda h: (h.frame_index, h.candidate_index))
            by_track[track.track_id] = tuple(hypotheses)
    if retry_enabled:
        all_artifacts.sort(key=lambda a: (
            a.track_id, a.hypothesis.frame_index, a.hypothesis.candidate_index,
        ))
        atomic_write_json(
            output_root / "diagnostics/matching_retries.json",
            {"schema_version": "cog4d_matching_retries_v1", "observations": retried},
        )
    total_seconds = perf_counter() - run_started
    atomic_write_json(
        output_root / "diagnostics/correspondence_timings.json",
        {
            "schema_version": "cog4d_correspondence_timings_v1",
            "render_and_request_materialization_seconds": preparation_seconds,
            "matching_seconds": matching_seconds,
            "lifting_and_persistence_seconds": lifting_seconds,
            "unattributed_seconds": max(
                0.0,
                total_seconds
                - preparation_seconds
                - matching_seconds
                - lifting_seconds,
            ),
            "total_seconds": total_seconds,
            "observation_count": observation_count,
            "candidate_request_count": candidate_request_count,
        },
    )
    return CorrespondenceStageResult(
        hypotheses_by_track=by_track,
        artifacts=tuple(all_artifacts),
        matching_meshes={
            obj.track_uid: obj.mesh.artifact.sha256
            for obj in completion.objects if obj.mesh is not None
        },
    )


def _materialize_pair_match(
    *,
    sequence_id: str,
    track_id: int,
    track_uid: str,
    frame_id: str,
    frame_index: int,
    timestamp_seconds: float,
    observation_confidence: float,
    rgb: NDArray[np.uint8],
    source_mask: NDArray[np.bool_],
    scene_validity: NDArray[np.bool_],
    scene: GeometryFrame,
    completed: CanonicalObjectRecord,
    candidate: CandidateRender,
    canonical_points: NDArray[np.float64],
    placement_source: str,
    pose_cue_sha256: str | None,
    retry: bool,
    output_root: Path,
) -> _PendingPairMatch:
    """Persist one request boundary before invoking any matcher backend."""

    crop = candidate.pixel_grid.crop_box_xyxy
    if crop is None:
        raise ValueError("candidate rendering must declare its source crop")
    x_min, y_min, x_max, y_max = crop
    masked_rgb = np.where(source_mask[..., None], rgb, 0)
    observation_image = masked_rgb[y_min:y_max, x_min:x_max]
    observation_mask = source_mask[y_min:y_max, x_min:x_max]
    # Keep the failed first attempt for diagnosis, including its original crop.
    directory = f"correspondences/{track_uid}/{frame_id}"
    if retry:
        directory += "/retry"
    prefix = f"{directory}/candidate_{candidate.candidate_index:03d}"
    observation_image_artifact = png_artifact(
        output_root, f"{prefix}/observation.png", observation_image
    )
    rendering_image_artifact = png_artifact(
        output_root, f"{prefix}/rendering.png", candidate.image
    )
    observation_mask_artifact = array_artifact(
        output_root, f"{prefix}/observation_mask.npy", observation_mask
    )
    rendering_validity_artifact = array_artifact(
        output_root, f"{prefix}/rendering_validity.npy", candidate.validity
    )
    point_index_artifact = array_artifact(
        output_root, f"{prefix}/point_index.npy", candidate.point_index
    )
    rotation = candidate.placement.rotation
    translation = candidate.placement.translation
    request = PairMatchRequest(
        sequence_id=sequence_id,
        track_uid=track_uid,
        frame_id=frame_id,
        frame_index=frame_index,
        candidate_index=candidate.candidate_index,
        observation_image=observation_image_artifact,
        rendering_image=rendering_image_artifact,
        observation_grid=candidate.pixel_grid,
        rendering_grid=candidate.pixel_grid,
        observation_mask=observation_mask_artifact,
        rendering_validity=rendering_validity_artifact,
        render_initialization=SimilarityTransform(
            scale=candidate.placement.scale,
            rotation=(
                (
                    float(rotation[0, 0]),
                    float(rotation[0, 1]),
                    float(rotation[0, 2]),
                ),
                (
                    float(rotation[1, 0]),
                    float(rotation[1, 1]),
                    float(rotation[1, 2]),
                ),
                (
                    float(rotation[2, 0]),
                    float(rotation[2, 1]),
                    float(rotation[2, 2]),
                ),
            ),
            translation=(
                float(translation[0]),
                float(translation[1]),
                float(translation[2]),
            ),
        ),
        render_initialization_source=placement_source,
    )
    return _PendingPairMatch(
        track_id=track_id,
        timestamp_seconds=timestamp_seconds,
        observation_confidence=observation_confidence,
        source_mask=source_mask,
        scene_validity=scene_validity,
        scene=scene,
        completed=completed,
        candidate_index=candidate.candidate_index,
        pixel_grid=candidate.pixel_grid,
        canonical_points=canonical_points,
        request=request,
        prefix=prefix,
        point_index_artifact=point_index_artifact,
        pose_cue_sha256=pose_cue_sha256,
    )


def _match_requests(
    matcher: DenseMatcherBackend,
    requests: tuple[PairMatchRequest, ...],
) -> tuple[PairMatchPayload, ...]:
    """Match one ordered track batch and validate the backend boundary."""

    if not requests:
        return ()
    if isinstance(matcher, BatchDenseMatcherBackend):
        payloads = matcher.match_many(requests)
        if not isinstance(payloads, tuple):
            raise TypeError("batch matcher must return a tuple of payloads")
    else:
        payloads = tuple(matcher.match(request) for request in requests)
    if len(payloads) != len(requests):
        raise ValueError(
            "matcher payload count mismatch: "
            f"expected {len(requests)}, received {len(payloads)}"
        )
    for index, (request, payload) in enumerate(zip(requests, payloads, strict=True)):
        if not isinstance(payload, PairMatchPayload):
            raise TypeError(
                f"matcher payload at index {index} is not a PairMatchPayload"
            )
        if payload.request != request:
            raise ValueError(
                "matcher payload request identity/order mismatch at index "
                f"{index}: expected {_request_identity(request)}, "
                f"received {_request_identity(payload.request)}"
            )
    return payloads


def _lift_and_persist(
    *,
    pending: _PendingPairMatch,
    payload: PairMatchPayload,
    min_correspondences: int,
    output_root: Path,
) -> tuple[HypothesisStageArtifact | None, HypothesisData | None]:
    """Lift one validated payload and persist its hypothesis artifacts."""

    request = pending.request
    prefix = pending.prefix
    payload_artifact = json_contract_artifact(
        output_root, f"{prefix}/pair_match.json", payload
    )
    point_index = np.asarray(
        load_npy(_inside_root(output_root, pending.point_index_artifact.path)),
        dtype=np.int32,
    )
    lookup = _PersistedRenderLookup(
        candidate_index=pending.candidate_index,
        pixel_grid=pending.pixel_grid,
        point_index=point_index,
        canonical_points=pending.canonical_points,
    )
    lifted = lift_matches_to_3d(
        payload=payload,
        candidate=lookup,
        scene_pointmap=pending.scene.world_points,
        scene_confidence=pending.scene.confidence,
        scene_validity=pending.scene_validity,
        observation_mask=pending.source_mask,
    )
    if not _has_usable_lifted_support(
        lifted.canonical_points,
        lifted.scene_points,
        lifted.weights,
        min_correspondences=min_correspondences,
    ):
        return None, None
    canonical_artifact = array_artifact(
        output_root, f"{prefix}/canonical_points.npy", lifted.canonical_points
    )
    scene_artifact = array_artifact(
        output_root, f"{prefix}/scene_points.npy", lifted.scene_points
    )
    weights_artifact = array_artifact(
        output_root, f"{prefix}/weights.npy", lifted.weights
    )
    observation_pixels_artifact = array_artifact(
        output_root,
        f"{prefix}/observation_source_pixels.npy",
        lifted.observation_source_pixels.astype(np.float64),
    )
    rendering_pixels_artifact = array_artifact(
        output_root,
        f"{prefix}/rendering_pixels.npy",
        lifted.rendering_pixels.astype(np.float64),
    )
    if pending.completed.mesh is None:
        raise AssertionError("successful completion record lost its mesh")
    hypothesis = CorrespondenceHypothesis(
        sequence_id=request.sequence_id,
        track_uid=request.track_uid,
        frame_id=request.frame_id,
        frame_index=request.frame_index,
        candidate_index=request.candidate_index,
        canonical_points=canonical_artifact,
        scene_points=scene_artifact,
        weights=weights_artifact,
        canonical_coordinate=pending.completed.mesh.coordinate,
        scene_coordinate=pending.scene.coordinate,
        support_count=len(lifted.canonical_points),
        mean_confidence=float(np.mean(lifted.weights)),
        pair_match_payload_sha256=json_sha256(payload),
        backend=payload.backend,
    )
    hypothesis_artifact = json_contract_artifact(
        output_root, f"{prefix}/hypothesis.json", hypothesis
    )
    hypothesis_digest = json_sha256(hypothesis)
    return (
        HypothesisStageArtifact(
            track_id=pending.track_id,
            payload=payload,
            payload_artifact=payload_artifact,
            hypothesis=hypothesis,
            hypothesis_artifact=hypothesis_artifact,
            point_index_artifact=pending.point_index_artifact,
            observation_pixels_artifact=observation_pixels_artifact,
            rendering_pixels_artifact=rendering_pixels_artifact,
            pose_cue_sha256=pending.pose_cue_sha256,
        ),
        HypothesisData(
            sequence_id=request.sequence_id,
            track_uid=request.track_uid,
            frame_id=request.frame_id,
            frame_index=request.frame_index,
            timestamp_seconds=pending.timestamp_seconds,
            observation_confidence=pending.observation_confidence,
            candidate_index=request.candidate_index,
            render_request=request,
            canonical_points=lifted.canonical_points,
            scene_points=lifted.scene_points,
            weights=lifted.weights,
            hypothesis_sha256=hypothesis_digest,
        ),
    )


def _has_usable_lifted_support(
    canonical_points: NDArray[np.float64],
    scene_points: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    min_correspondences: int,
) -> bool:
    """Return whether one lifted candidate can enter the grounding solver."""

    canonical = np.asarray(canonical_points, dtype=np.float64)
    scene = np.asarray(scene_points, dtype=np.float64)
    confidence = np.asarray(weights, dtype=np.float64).reshape(-1)
    count = len(canonical)
    if count < max(3, min_correspondences):
        return False
    if canonical.shape != (count, 3) or scene.shape != canonical.shape:
        return False
    if confidence.shape != (count,):
        return False
    if not (
        np.isfinite(canonical).all()
        and np.isfinite(scene).all()
        and np.isfinite(confidence).all()
    ):
        return False
    return bool(np.all(confidence >= 0.0) and float(np.sum(confidence)) > 0.0)


def _request_identity(request: PairMatchRequest) -> tuple[str, str, str, int, int]:
    return (
        request.sequence_id,
        request.track_uid,
        request.frame_id,
        request.frame_index,
        request.candidate_index,
    )


def _read_rgb(
    path: Path | str, *, expected_shape: tuple[int, int]
) -> NDArray[np.uint8]:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    if rgb.shape[:2] != expected_shape:
        raise ValueError(
            f"RGB/scene shape mismatch: rgb={rgb.shape[:2]} scene={expected_shape}"
        )
    return rgb


def _inside_root(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    path = (resolved_root / relative_path).resolve()
    if path != resolved_root and resolved_root not in path.parents:
        raise ValueError(f"artifact escapes run root: {relative_path}")
    return path


def _up_axis_index(completed: CanonicalObjectRecord) -> int:
    if completed.mesh is None:
        raise ValueError("successful completion record lost its mesh")
    matches = [
        index
        for index, axis in enumerate(completed.mesh.coordinate.axes)
        if axis.endswith("_up")
    ]
    if len(matches) != 1:
        raise ValueError(
            "canonical coordinate must declare exactly one up axis: "
            f"{completed.mesh.coordinate.axes}"
        )
    return matches[0]


def _completion_initial_placement(
    *,
    completion: CompletionManifest,
    completed: CanonicalObjectRecord,
    geometry_by_id: dict[str, GeometryFrame],
    source: str,
) -> CoarsePlacement | None:
    """Resolve the one track-level SAM3D placement cue in scene coordinates."""

    if source == "legacy_extent":
        return None
    if source != "completion_reference":
        raise ValueError(f"unsupported coarse placement source: {source}")
    if completion.backend.name != "sam3d":
        raise ValueError(
            "completion_reference coarse placement requires the SAM3D backend"
        )
    if completed.mesh is None:
        raise ValueError("successful completion record lost its mesh")
    reference_frame = completed.actual_reference_frame
    if reference_frame is None:
        raise ValueError(
            f"SAM3D track {completed.track_uid} has no actual reference frame"
        )
    reference_geometry = geometry_by_id.get(reference_frame)
    if reference_geometry is None:
        raise ValueError(
            f"SAM3D track {completed.track_uid} references unknown frame "
            f"{reference_frame}"
        )
    try:
        return completion_cue_to_scene_placement(
            transform=completed.transform,
            canonical_coordinate=completed.mesh.coordinate,
            reference_c2w=reference_geometry.c2w,
        )
    except ValueError as error:
        raise ValueError(
            f"invalid SAM3D placement cue for track {completed.track_uid}: {error}"
        ) from error


def _pose_cue_lookup(
    *,
    pose_initialization: PoseInitializationManifest | None,
    completion: CompletionManifest,
    sequence_id: str,
    required: bool,
) -> dict[tuple[int, int, str], Sam3DPoseCue]:
    """Validate and index exact-frame pose cues for candidate rendering."""

    if pose_initialization is None:
        if required:
            raise ValueError(
                "sam3d_stage1_per_observation requires a pose initialization manifest"
            )
        return {}
    if pose_initialization.sequence_id != sequence_id:
        raise ValueError("pose initialization targets a different sequence")
    if pose_initialization.completion_manifest_sha256 != json_sha256(completion):
        raise ValueError("pose initialization references a different completion")
    lookup: dict[tuple[int, int, str], Sam3DPoseCue] = {}
    for track in pose_initialization.tracks:
        for cue in track.observations:
            key = (track.track_id, cue.frame_index, cue.frame_id)
            if key in lookup:
                raise ValueError("pose initialization contains duplicate cue identity")
            lookup[key] = cue
    return lookup


def _load_mask(root: Path, artifact: ArrayArtifact) -> NDArray[np.bool_]:
    path = _inside_root(root, artifact.path)
    if sha256_file(path) != artifact.sha256:
        raise ValueError("matching support hash mismatch")
    mask = load_npy(path)
    if mask.dtype != np.bool_ or mask.shape != artifact.shape:
        raise ValueError("invalid matching support mask")
    return np.asarray(mask, dtype=np.bool_)


def _load_matching_support(
    root: Path, artifact: ArrayArtifact, mask: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    recovered = _load_mask(root, artifact)
    if recovered.shape != mask.shape or np.any(recovered & ~mask):
        raise ValueError("matching support must lie inside the track mask")
    return recovered


def _depth_retry_masks(
    root: Path,
    record: TrackObservationRecord | None,
    observation: TrackObservation,
    scene: GeometryFrame,
    *,
    min_support: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]] | None:
    """Use only the original owned silhouette and camera Z for depth retries."""
    if (
        record is None
        or record.frame_id != scene.frame_id
        or record.frame_index != scene.frame_index
        or observation.frame_id != scene.frame_id
        or observation.frame_index != scene.frame_index
        or record.status is not ObservationStatus.ACCEPTED
    ):
        raise ValueError("inconsistent depth retry observation identity")
    if record.owned_mask is None:
        raise ValueError("depth retry requires an owned mask")
    owned = _load_matching_support(root, record.owned_mask, observation.mask)
    support = coherent_depth_support(
        owned,
        scene.pointmap[..., 2],
        scene.world_points,
        scene.confidence,
        min_support=min_support,
    )
    if record.retry_support is not None:
        saved = _load_matching_support(root, record.retry_support, owned)
        if (
            record.valid_point_count != 0
            or support is None
            or not np.array_equal(saved, support)
        ):
            raise ValueError("inconsistent persisted depth retry support")
    return None if support is None else (owned, support)


def _reference_scene_partial(
    *,
    track: ObjectTrack,
    completed: CanonicalObjectRecord,
    geometry_by_index: dict[int, GeometryFrame],
    min_confidence: float,
    required: bool,
    recovered_mask: NDArray[np.bool_] | None = None,
    area_support: tuple[Path, dict[tuple[str, int], TrackObservationRecord], int]
    | None = None,
) -> NDArray[np.float64] | None:
    """Load world-space support for the actual completion reference frame."""

    if not required:
        return None
    reference_frame = completed.actual_reference_frame
    observation = next(
        (item for item in track.observations if item.frame_id == reference_frame), None
    )
    if observation is None:
        raise ValueError(
            f"SAM3D track {completed.track_uid} has no observation for reference "
            f"frame {reference_frame}"
        )
    scene = geometry_by_index.get(observation.frame_index)
    if scene is None or scene.frame_id != observation.frame_id:
        raise ValueError(
            f"SAM3D track {completed.track_uid} has inconsistent reference geometry"
        )
    valid = _scene_support_mask(scene, min_confidence=min_confidence)
    source_mask = np.asarray(observation.mask, dtype=np.bool_) & valid
    if recovered_mask is not None:
        if recovered_mask.shape != source_mask.shape or np.any(
            recovered_mask & ~observation.mask
        ):
            raise ValueError("recovered reference lies outside track mask")
        source_mask = recovered_mask
    elif area_support is not None and np.count_nonzero(source_mask) < 3:
        # Geometry-valid area can select a low-confidence reference. Reuse
        # only the checked matching evidence from that same observation.
        root, records, minimum = area_support
        item = records.get((track.track_uid, observation.frame_index))
        if (
            item is not None
            and item.frame_id == observation.frame_id
            and item.frame_index == observation.frame_index
            and item.status is ObservationStatus.ACCEPTED
            and item.owned_mask is not None
        ):
            if item.matching_support is not None:
                owned = _load_matching_support(root, item.owned_mask, observation.mask)
                support = _load_matching_support(root, item.matching_support, owned)
                if (
                    np.count_nonzero(support) < minimum
                    or not np.isfinite(scene.world_points[support]).all()
                ):
                    raise ValueError("invalid reference matching support")
                source_mask = support
            elif item.retry_support is not None:
                masks = _depth_retry_masks(
                    root, item, observation, scene, min_support=minimum
                )
                if masks is not None:
                    source_mask = masks[1]
    partial = np.asarray(scene.world_points[source_mask], dtype=np.float64)
    if len(partial) < 3:
        raise ValueError(
            f"SAM3D track {completed.track_uid} reference frame {reference_frame} "
            "has insufficient world-space support"
        )
    return partial


def _scene_confidence_threshold(config: FullCog4DConfig) -> float:
    """Resolve the correspondence-specific Pi3X support threshold.

    Persisted pointmaps retain raw finite points and calibrated confidence even
    when the foundation validity mask used a stricter scene-reconstruction gate.
    Matching may therefore select a lower, explicitly hashed threshold without
    changing the retained observed environment.
    """

    value = config.matching.options.get(
        "scene_confidence_threshold",
        config.foundation.pipeline.min_confidence,
    )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("matching.options.scene_confidence_threshold must be numeric")
    threshold = float(value)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "matching.options.scene_confidence_threshold must lie in [0, 1]"
        )
    return threshold


def _scene_support_mask(
    scene: GeometryFrame,
    *,
    min_confidence: float,
) -> NDArray[np.bool_]:
    """Select finite raw scene points for correspondence construction."""

    return np.asarray(
        np.isfinite(scene.world_points).all(axis=2)
        & np.isfinite(scene.confidence)
        & (scene.confidence >= min_confidence),
        dtype=np.bool_,
    )
