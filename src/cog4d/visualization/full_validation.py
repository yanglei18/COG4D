"""Terminal provenance closure for post-hoc full-run visualizations."""

from __future__ import annotations

from cog4d.contracts import (
    CompletionManifest,
    CompletionStatus,
    CorrespondenceHypothesis,
    FullRunManifest,
    FullSceneManifest,
    GroundedTrack,
    HypothesisArtifactRecord,
    RunManifest,
    SceneDecompositionManifest,
    SequenceManifest,
    json_sha256,
)
from cog4d.io.mesh import read_ply_counts
from cog4d.visualization.artifacts import ArtifactLoader, VisualizationSourceError

LoadedHypotheses = dict[
    str,
    tuple[HypothesisArtifactRecord, CorrespondenceHypothesis],
]


def _expected_sequence_frames(
    sequence: SequenceManifest,
) -> tuple[tuple[int, str, float], ...]:
    return tuple(
        (
            item.frame_index,
            item.frame_id,
            (
                float(item.timestamp)
                if item.timestamp is not None
                else float(item.frame_index)
            ),
        )
        for item in sequence.frames
    )


def _validate_grounded_completion_links(
    *,
    completion: CompletionManifest,
    grounded_tracks: tuple[GroundedTrack, ...],
    full: FullRunManifest,
    scene: FullSceneManifest,
    loader: ArtifactLoader,
) -> None:
    completion_digest = json_sha256(completion)
    completed = {
        item.track_id: item
        for item in completion.objects
        if item.status is CompletionStatus.SUCCESS and item.mesh is not None
    }
    for track in grounded_tracks:
        source = completed.get(track.track_id)
        if source is None or source.track_uid != track.track_uid or source.mesh is None:
            raise VisualizationSourceError(
                "grounded canonical mesh does not come from successful completion"
            )
        if source.mesh != track.canonical_mesh:
            from cog4d.grounding.shape_artifact import validate_shape_link

            try:
                validate_shape_link(loader.root, source.mesh, track, full)
            except (ValueError, TypeError, OSError, OverflowError) as error:
                raise VisualizationSourceError(
                    "grounded canonical mesh does not come from successful "
                    f"completion: {error}"
                ) from error
        if (
            track.completion_manifest_sha256 != completion_digest
            or track.completion_config_hash != completion.config_hash
            or track.grounding_config_hash != full.grounding_config_hash
        ):
            raise VisualizationSourceError(
                "grounded track and completion/grounding configurations disagree"
            )
        if track.scene_coordinate != scene.coordinate:
            raise VisualizationSourceError(
                "grounded track and full scene use different coordinates"
            )
        mesh_path = loader.path(track.canonical_mesh.artifact)
        vertex_count, face_count = read_ply_counts(mesh_path)
        if (
            vertex_count != track.canonical_mesh.vertex_count
            or face_count != track.canonical_mesh.face_count
        ):
            raise VisualizationSourceError(
                "grounded canonical mesh header disagrees with completion"
            )


def _validate_hypothesis_coordinates(
    *,
    completion: CompletionManifest,
    hypotheses: LoadedHypotheses,
    scene: FullSceneManifest,
) -> None:
    completed = {
        item.track_id: item
        for item in completion.objects
        if item.status is CompletionStatus.SUCCESS and item.mesh is not None
    }
    for record, hypothesis in hypotheses.values():
        source = completed.get(record.track_id)
        if (
            source is None
            or source.mesh is None
            or source.track_uid != record.track_uid
        ):
            raise VisualizationSourceError(
                "correspondence hypothesis has no completed canonical object"
            )
        if hypothesis.canonical_coordinate != source.mesh.coordinate:
            raise VisualizationSourceError(
                "hypothesis and completion geometry use different coordinates"
            )
        if hypothesis.scene_coordinate != scene.coordinate:
            raise VisualizationSourceError(
                "hypothesis and composed scene use different coordinates"
            )


def validate_terminal_scene_graph(
    *,
    full: FullRunManifest,
    run: RunManifest,
    sequence: SequenceManifest,
    decomposition: SceneDecompositionManifest,
    completion: CompletionManifest | None,
    grounded_tracks: tuple[GroundedTrack, ...],
    hypotheses: LoadedHypotheses,
    scene: FullSceneManifest,
    loader: ArtifactLoader,
) -> None:
    """Require one complete, coordinate-consistent terminal provenance graph."""

    if completion is None:
        raise VisualizationSourceError(
            "completion manifest is unavailable; terminal views are not verifiable"
        )
    completion_digest = json_sha256(completion)
    if scene.sequence_id != sequence.sequence_id:
        raise VisualizationSourceError("full scene targets a different sequence")
    if scene.sequence_manifest_sha256 != run.input_manifest_sha256:
        raise VisualizationSourceError(
            "full scene references a different sequence manifest"
        )
    if scene.decomposition_manifest_sha256 != json_sha256(decomposition):
        raise VisualizationSourceError(
            "full scene references a different decomposition manifest"
        )
    if scene.completion_manifest_sha256 != completion_digest:
        raise VisualizationSourceError(
            "full scene references a different completion manifest"
        )
    if (
        scene.completion_config_hash != completion.config_hash
        or scene.completion_config_hash != full.foundation_config_hash
        or scene.grounding_config_hash != full.grounding_config_hash
    ):
        raise VisualizationSourceError(
            "full scene and terminal stage configurations disagree"
        )
    if scene.observed_environment != decomposition.unowned_observed_environment:
        raise VisualizationSourceError(
            "full scene does not retain the decomposed observed environment"
        )
    if scene.tracks != grounded_tracks:
        raise VisualizationSourceError(
            "full scene and grounded-track artifacts disagree"
        )
    scene_frames = tuple(
        (item.frame_index, item.frame_id, item.timestamp_seconds)
        for item in scene.frames
    )
    if scene_frames != _expected_sequence_frames(sequence):
        raise VisualizationSourceError(
            "full-scene frame identities/timestamps differ from the input sequence"
        )
    _validate_grounded_completion_links(
        completion=completion,
        grounded_tracks=grounded_tracks,
        full=full,
        scene=scene,
        loader=loader,
    )
    _validate_hypothesis_coordinates(
        completion=completion,
        hypotheses=hypotheses,
        scene=scene,
    )
