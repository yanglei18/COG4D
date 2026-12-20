"""Validation helpers for optional materialized scene-frame exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cog4d.contracts import FullRunManifest, FullSceneManifest
from cog4d.io.artifacts import safe_artifact_path
from cog4d.io.mesh import read_ascii_ply_vertices


def scene_export_metadata_errors(
    root: Path,
    scene: FullSceneManifest,
    manifest: FullRunManifest,
) -> list[str]:
    """Validate derived-export declarations without reading their payloads."""

    if not manifest.scene_exports:
        return []
    errors: list[str] = []
    if manifest.scene_exports_manifest is None:
        return ["scene exports have no scene-export manifest"]
    try:
        safe_artifact_path(root, manifest.scene_exports_manifest.path)
    except ValueError as error:
        errors.append(str(error))
    frames = {(item.frame_index, item.frame_id): item for item in scene.frames}
    exports = {
        (item.frame_index, item.frame_id): item for item in manifest.scene_exports
    }
    if set(frames) != set(exports):
        errors.append("scene exports do not cover exactly the full-scene frames")
        return errors
    track_points = {
        track.track_id: track.canonical_mesh.vertex_count for track in scene.tracks
    }
    for key, frame in frames.items():
        export = exports[key]
        try:
            safe_artifact_path(root, export.point_cloud.path)
        except ValueError as error:
            errors.append(str(error))
        if export.point_cloud.coordinate != scene.coordinate:
            errors.append("scene export uses a different coordinate system")
        expected_count = scene.observed_environment.point_count + sum(
            track_points[state.track_id] for state in frame.objects
        )
        if export.point_cloud.point_count != expected_count:
            errors.append("scene export point count differs from composed scene state")
    return errors


def legacy_scene_export_payload_errors(
    root: Path,
    scene: FullSceneManifest,
    manifest: FullRunManifest,
) -> list[str]:
    """Preserve strict v2 verification without burdening new layered v3 runs."""

    errors: list[str] = []
    frames = {(item.frame_index, item.frame_id): item for item in scene.frames}
    exports = {
        (item.frame_index, item.frame_id): item for item in manifest.scene_exports
    }
    if set(frames) != set(exports):
        return ["scene exports do not cover exactly the full-scene frames"]
    try:
        environment, _ = read_ascii_ply_vertices(
            safe_artifact_path(root, scene.observed_environment.path)
        )
        canonical_vertices = {
            track.track_id: read_ascii_ply_vertices(
                safe_artifact_path(root, track.canonical_mesh.artifact.path)
            )[0]
            for track in scene.tracks
        }
    except (OSError, TypeError, ValueError) as error:
        return [f"cannot reconstruct deterministic scene exports: {error}"]
    for key, frame in frames.items():
        point_parts: list[np.ndarray] = [environment]
        for state in frame.objects:
            vertices = canonical_vertices[state.track_id]
            rotation = np.asarray(state.pose.rotation, dtype=np.float64)
            translation = np.asarray(state.pose.translation, dtype=np.float64)
            transformed = state.effective_scale * (vertices @ rotation.T) + translation
            point_parts.append(np.asarray(transformed, dtype=np.float32))
        expected = np.concatenate(point_parts, axis=0)
        try:
            actual, _ = read_ascii_ply_vertices(
                safe_artifact_path(root, exports[key].point_cloud.path)
            )
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"invalid materialized scene export: {error}")
            continue
        if actual.shape != expected.shape or not np.allclose(
            actual,
            expected,
            rtol=1e-6,
            atol=1e-6,
        ):
            errors.append(
                "scene export points differ from deterministic scene composition"
            )
    return errors

