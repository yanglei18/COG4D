"""Contract conversion and materialized object-complete scene composition."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cog4d.contracts import (
    BackendProvenance,
    CanonicalMeshRecord,
    CoordinateMetadata,
    FrameRecord,
    FullSceneManifest,
    GroundedObservation,
    GroundedTrack,
    GroundingDiagnostics,
    PointCloudArtifact,
    PoseTrajectory,
    RigidTransform,
    SceneExportRecord,
    SceneFrame,
    SceneObjectState,
)
from cog4d.contracts.transforms import Matrix3
from cog4d.grounding.geometry import rotation_exp, rotation_log
from cog4d.grounding.models import TrackGroundingSolution
from cog4d.io import point_cloud_artifact
from cog4d.io.mesh import read_ascii_ply_vertices


def build_grounded_track(
    *,
    solution: TrackGroundingSolution,
    track_id: int,
    canonical_mesh: CanonicalMeshRecord,
    scene_coordinate: CoordinateMetadata,
    completion_manifest_sha256: str,
    completion_config_hash: str,
    grounding_config_hash: str,
) -> GroundedTrack:
    observations = tuple(
        GroundedObservation(
            frame_id=item.frame_id,
            frame_index=item.frame_index,
            timestamp_seconds=item.timestamp_seconds,
            selected_candidate_index=item.selected_candidate_index,
            pose=RigidTransform(
                rotation=_matrix3(item.pose.rotation),
                translation=(
                    float(item.pose.translation[0]),
                    float(item.pose.translation[1]),
                    float(item.pose.translation[2]),
                ),
            ),
            support_count=item.support_count,
            inlier_count=item.inlier_count,
            residual=item.residual,
            confidence=item.confidence,
            hypothesis_sha256=item.hypothesis_sha256,
            scale=item.scale,
        )
        for item in solution.observations
    )
    return GroundedTrack(
        sequence_id=solution.sequence_id,
        track_id=track_id,
        track_uid=solution.track_uid,
        canonical_mesh=canonical_mesh,
        scene_coordinate=scene_coordinate,
        shared_scale=solution.shared_scale,
        scale_mode=solution.scale_mode,
        trajectory=PoseTrajectory(observations=observations),
        completion_manifest_sha256=completion_manifest_sha256,
        completion_config_hash=completion_config_hash,
        grounding_config_hash=grounding_config_hash,
        diagnostics=GroundingDiagnostics(
            converged=solution.converged,
            iterations=solution.iterations,
            objective_history=solution.objective_history,
            termination_reason=(
                "converged" if solution.converged else "maximum_iterations"
            ),
        ),
        backend=BackendProvenance(
            name="track_level_joint_grounding",
            config_hash=grounding_config_hash,
            device="cpu",
            dtype="float64",
        ),
    )


def compose_full_scene(
    *,
    sequence_id: str,
    frames: tuple[FrameRecord, ...],
    coordinate: CoordinateMetadata,
    observed_environment: PointCloudArtifact,
    tracks: tuple[GroundedTrack, ...],
    sequence_manifest_sha256: str,
    decomposition_manifest_sha256: str,
    completion_manifest_sha256: str,
    completion_config_hash: str,
    grounding_config_hash: str,
    interpolate_missing_poses: bool = False,
) -> FullSceneManifest:
    ordered_tracks = tuple(sorted(tracks, key=lambda item: item.track_id))
    scene_frames = tuple(
        SceneFrame(
            frame_id=frame.frame_id,
            frame_index=frame.frame_index,
            timestamp_seconds=(
                float(frame.timestamp)
                if frame.timestamp is not None
                else float(frame.frame_index)
            ),
            objects=tuple(
                state
                for track in ordered_tracks
                if (
                    state := _scene_object_state(
                        track,
                        frame,
                        interpolate_missing=interpolate_missing_poses,
                    )
                )
                is not None
            ),
        )
        for frame in frames
    )
    return FullSceneManifest(
        sequence_id=sequence_id,
        coordinate=coordinate,
        observed_environment=observed_environment,
        tracks=ordered_tracks,
        frames=scene_frames,
        sequence_manifest_sha256=sequence_manifest_sha256,
        decomposition_manifest_sha256=decomposition_manifest_sha256,
        completion_manifest_sha256=completion_manifest_sha256,
        completion_config_hash=completion_config_hash,
        grounding_config_hash=grounding_config_hash,
    )


def _scene_object_state(
    track: GroundedTrack,
    frame: FrameRecord,
    *,
    interpolate_missing: bool,
) -> SceneObjectState | None:
    observations = track.trajectory.observations
    exact = next(
        (item for item in observations if item.frame_index == frame.frame_index),
        None,
    )
    if exact is not None:
        pose = exact.pose
        scale = exact.scale
        candidate_index = exact.selected_candidate_index
        state_source = "grounded_observation"
    elif not interpolate_missing or not observations:
        return None
    else:
        state_source = "temporal_interpolation"
        target_time = (
            float(frame.timestamp)
            if frame.timestamp is not None
            else float(frame.frame_index)
        )
        previous = next(
            (
                item
                for item in reversed(observations)
                if item.timestamp_seconds < target_time
            ),
            None,
        )
        following = next(
            (item for item in observations if item.timestamp_seconds > target_time),
            None,
        )
        if previous is None:
            nearest = observations[0]
            pose = nearest.pose
            scale = nearest.scale
            candidate_index = nearest.selected_candidate_index
        elif following is None:
            nearest = observations[-1]
            pose = nearest.pose
            scale = nearest.scale
            candidate_index = nearest.selected_candidate_index
        else:
            duration = following.timestamp_seconds - previous.timestamp_seconds
            alpha = float(
                np.clip((target_time - previous.timestamp_seconds) / duration, 0.0, 1.0)
            )
            pose = _interpolate_rigid_transform(previous.pose, following.pose, alpha)
            scale = (
                (1.0 - alpha) * previous.scale + alpha * following.scale
                if previous.scale is not None and following.scale is not None
                else None
            )
            candidate_index = (
                previous.selected_candidate_index
                if alpha <= 0.5
                else following.selected_candidate_index
            )
    return SceneObjectState(
        track_id=track.track_id,
        track_uid=track.track_uid,
        shared_scale=track.shared_scale,
        scale=scale,
        pose=pose,
        selected_candidate_index=candidate_index,
        state_source=state_source,
    )


def _interpolate_rigid_transform(
    first: RigidTransform,
    second: RigidTransform,
    alpha: float,
) -> RigidTransform:
    first_rotation = np.asarray(first.rotation, dtype=np.float64)
    second_rotation = np.asarray(second.rotation, dtype=np.float64)
    relative = second_rotation @ first_rotation.T
    rotation = rotation_exp(alpha * rotation_log(relative)) @ first_rotation
    first_translation = np.asarray(first.translation, dtype=np.float64)
    second_translation = np.asarray(second.translation, dtype=np.float64)
    translation = (1.0 - alpha) * first_translation + alpha * second_translation
    return RigidTransform(
        rotation=_matrix3(rotation),
        translation=(
            float(translation[0]),
            float(translation[1]),
            float(translation[2]),
        ),
    )


def export_composed_pointclouds(
    *,
    manifest: FullSceneManifest,
    run_root: Path,
) -> tuple[SceneExportRecord, ...]:
    """Materialize each scene state as background plus transformed object vertices."""

    environment_path = _inside_root(run_root, manifest.observed_environment.path)
    environment_points, environment_colors = read_ascii_ply_vertices(environment_path)
    if environment_colors is None:
        environment_colors = np.full((len(environment_points), 3), 170, dtype=np.uint8)
    mesh_data = {
        track.track_id: read_ascii_ply_vertices(
            _inside_root(run_root, track.canonical_mesh.artifact.path)
        )
        for track in manifest.tracks
    }
    track_by_id = {track.track_id: track for track in manifest.tracks}
    records: list[SceneExportRecord] = []
    for frame in manifest.frames:
        point_parts: list[np.ndarray] = [environment_points]
        color_parts: list[np.ndarray] = [environment_colors]
        for state in frame.objects:
            vertices, colors = mesh_data[state.track_id]
            pose = state.pose
            rotation = np.asarray(pose.rotation, dtype=np.float64)
            translation = np.asarray(pose.translation, dtype=np.float64)
            transformed = state.effective_scale * (vertices @ rotation.T) + translation
            point_parts.append(np.asarray(transformed, dtype=np.float32))
            if colors is None:
                color = _track_color(track_by_id[state.track_id].track_id)
                colors = np.tile(color[None, :], (len(vertices), 1))
            color_parts.append(colors)
        points = np.concatenate(point_parts, axis=0)
        colors = np.concatenate(color_parts, axis=0)
        point_cloud = point_cloud_artifact(
            run_root,
            f"scene_frames/{frame.frame_id}.ply",
            points,
            manifest.coordinate,
            colors=colors,
        )
        records.append(
            SceneExportRecord(
                sequence_id=manifest.sequence_id,
                frame_id=frame.frame_id,
                frame_index=frame.frame_index,
                point_cloud=point_cloud,
            )
        )
    return tuple(records)


def _matrix3(value: np.ndarray) -> Matrix3:
    return tuple(tuple(float(item) for item in row) for row in value)  # type: ignore[return-value]


def _inside_root(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    path = (resolved_root / relative_path).resolve()
    if resolved_root not in path.parents:
        raise ValueError(f"artifact escapes run root: {relative_path}")
    return path


def _track_color(track_id: int) -> np.ndarray:
    palette = np.asarray(
        [
            (45, 175, 210),
            (236, 142, 48),
            (125, 190, 95),
            (184, 105, 196),
        ],
        dtype=np.uint8,
    )
    return np.asarray(palette[track_id % len(palette)], dtype=np.uint8)
