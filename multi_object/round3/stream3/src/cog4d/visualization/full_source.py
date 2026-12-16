"""Verified terminal/partial full-run artifact loading for visualization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from cog4d.contracts import (
    CompletionManifest,
    FullRunManifest,
    FullSceneManifest,
    GroundedTrack,
    HypothesisArtifactRecord,
    RunManifest,
    SceneDecompositionManifest,
    SceneExportRecord,
    SequenceManifest,
    TrackManifest,
    correspondence_manifest_payload,
    full_run_complete_payload,
    grounding_manifest_payload,
    scene_exports_manifest_payload,
)
from cog4d.io.artifacts import load_json, sha256_file
from cog4d.runtime.grounding_outcome_verify import (
    read_grounding_config,
    read_grounding_outcomes,
)
from cog4d.visualization.artifacts import (
    ArtifactLoader,
    VisualizationSourceError,
)
from cog4d.visualization.full_validation import validate_terminal_scene_graph
from cog4d.visualization.models import VisualizationStage
from cog4d.visualization.validation import (
    accepted_hypothesis_records,
    authoritative_manifest,
    validate_grounding,
    validate_hypotheses,
)


@dataclass(frozen=True, slots=True)
class FullVisualizationArtifacts:
    hypotheses: tuple[HypothesisArtifactRecord, ...]
    grounded_tracks: tuple[GroundedTrack, ...]
    full_scene: FullSceneManifest | None
    scene_exports: tuple[SceneExportRecord, ...]
    source_manifest_sha256: str
    warnings: tuple[str, ...]


def _terminal_warnings(
    loader: ArtifactLoader,
    full: FullRunManifest,
    full_path: Path,
    *,
    scene_frame_count: int,
) -> tuple[str, ...]:
    marker_path = loader.root_file("full_run_complete.json", required=False)
    if marker_path is None:
        return (
            "full run has no terminal marker; visualized the persisted partial graph",
        )
    expected = full_run_complete_payload(
        manifest=full,
        full_run_manifest_sha256=sha256_file(full_path),
        scene_frame_count=scene_frame_count,
    )
    if load_json(marker_path) != expected:
        raise VisualizationSourceError(
            "full_run_complete.json does not authenticate full_run_manifest.json"
        )
    return ()


def load_full_visualization_artifacts(
    *,
    loader: ArtifactLoader,
    full_path: Path,
    run_path: Path,
    run_manifest: RunManifest,
    sequence: SequenceManifest,
    tracks: TrackManifest,
    decomposition: SceneDecompositionManifest,
    completion: CompletionManifest | None,
    stage: VisualizationStage,
    prior_warnings: tuple[str, ...],
) -> FullVisualizationArtifacts:
    """Load the full graph while isolating optional grounding/composition failures."""

    try:
        full = FullRunManifest.read_json(full_path)
    except (OSError, TypeError, ValueError) as error:
        raise VisualizationSourceError(
            f"invalid full_run_manifest.json: {error}"
        ) from error
    if (
        full.sequence_id != run_manifest.sequence_id
        or full.foundation_config_hash != run_manifest.config_hash
    ):
        raise VisualizationSourceError(
            "full and foundation manifests disagree on sequence/configuration"
        )
    if completion is None:
        raise VisualizationSourceError(
            "completion manifest is unavailable; terminal views are not verifiable"
        )
    foundation_path = authoritative_manifest(
        loader,
        full.foundation_run_manifest,
        "run_manifest.json",
    )
    if foundation_path != run_path.resolve():
        raise VisualizationSourceError(
            "full run does not reference the root run_manifest.json"
        )
    correspondence_path = authoritative_manifest(
        loader,
        full.correspondence_manifest,
        "correspondence_manifest.json",
    )
    if load_json(correspondence_path) != correspondence_manifest_payload(
        sequence_id=full.sequence_id,
        config_hash=full.correspondence_config_hash,
        hypotheses=full.hypotheses,
    ):
        raise VisualizationSourceError(
            "correspondence manifest differs from full-run records"
        )
    hypotheses, ignored_hypothesis_count = accepted_hypothesis_records(
        tracks=tracks,
        records=tuple(full.hypotheses),
    )
    loaded = validate_hypotheses(
        loader=loader,
        sequence=sequence,
        tracks=tracks,
        records=hypotheses,
        config_hash=full.correspondence_config_hash,
    )
    grounding_path = authoritative_manifest(
        loader,
        full.grounding_manifest,
        "grounding_manifest.json",
    )
    try:
        grounding_payload = load_json(grounding_path)
        outcomes = read_grounding_outcomes(grounding_payload)
        grounding_config = read_grounding_config(
            grounding_payload, full.grounding_config_hash
        )
        expected_grounding = grounding_manifest_payload(
            sequence_id=full.sequence_id,
            config_hash=full.grounding_config_hash,
            records=full.grounding,
            outcomes=outcomes,
            grounding_config=(
                None if grounding_config is None else asdict(grounding_config)
            ),
        )
    except (OSError, TypeError, ValueError) as error:
        raise VisualizationSourceError(
            f"invalid grounding manifest: {error}"
        ) from error
    if grounding_payload != expected_grounding:
        raise VisualizationSourceError(
            "grounding manifest differs from full-run records"
        )
    grounded_tracks = validate_grounding(
        loader=loader,
        sequence=sequence,
        tracks=tracks,
        records=tuple(full.grounding),
        hypotheses=loaded,
        config_hash=full.grounding_config_hash,
    )
    terminal_scene = loader.contract(
        full.full_scene_manifest,
        FullSceneManifest,
    )
    validate_terminal_scene_graph(
        full=full,
        run=run_manifest,
        sequence=sequence,
        decomposition=decomposition,
        completion=completion,
        grounded_tracks=grounded_tracks,
        hypotheses=loaded,
        scene=terminal_scene,
        loader=loader,
    )
    warnings = prior_warnings + _terminal_warnings(
        loader,
        full,
        full_path,
        scene_frame_count=len(terminal_scene.frames),
    )
    if ignored_hypothesis_count:
        warnings += (
            "ignored "
            f"{ignored_hypothesis_count} legacy correspondence hypotheses outside "
            "the persisted accepted-observation domain",
        )

    full_scene: FullSceneManifest | None = (
        terminal_scene if stage in {"all", "scene"} else None
    )
    scene_exports: tuple[SceneExportRecord, ...] = ()
    if stage in {"all", "scene"} and full.scene_exports:
        if full.scene_exports_manifest is None:
            raise VisualizationSourceError(
                "scene-export records have no authenticated manifest"
            )
        exports_path = authoritative_manifest(
            loader,
            full.scene_exports_manifest,
            "scene_exports.json",
        )
        if load_json(exports_path) != scene_exports_manifest_payload(
            sequence_id=full.sequence_id,
            config_hash=full.composition_config_hash,
            records=full.scene_exports,
        ):
            raise VisualizationSourceError(
                "scene-export manifest differs from full-run records"
            )
        scene_exports = tuple(full.scene_exports)
        frame_keys = tuple(
            (item.frame_index, item.frame_id) for item in terminal_scene.frames
        )
        export_keys = tuple(
            (item.frame_index, item.frame_id) for item in scene_exports
        )
        if export_keys != frame_keys:
            raise VisualizationSourceError(
                "scene exports and full-scene frames disagree"
            )
        if any(
            item.point_cloud.coordinate != terminal_scene.coordinate
            for item in scene_exports
        ):
            raise VisualizationSourceError(
                "scene exports and full scene use different coordinates"
            )
    elif stage == "all" and full.scene_exports_manifest is not None:
        raise VisualizationSourceError(
            "scene-export manifest is present without scene-export records"
        )
    return FullVisualizationArtifacts(
        hypotheses=hypotheses,
        grounded_tracks=grounded_tracks,
        full_scene=full_scene,
        scene_exports=scene_exports,
        source_manifest_sha256=sha256_file(full_path),
        warnings=warnings,
    )
