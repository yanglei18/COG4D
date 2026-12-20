"""Typed and hash-checked loading of visualization source artifacts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, TypeVar, overload

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from cog4d.contracts import (
    ArrayArtifact,
    CompletionManifest,
    FileArtifact,
    FullSceneManifest,
    GeometryManifest,
    GroundedTrack,
    HypothesisArtifactRecord,
    JsonContract,
    ObjectQueries,
    PointCloudArtifact,
    RunManifest,
    SceneDecompositionManifest,
    SceneExportRecord,
    SequenceManifest,
    TrackManifest,
)
from cog4d.contracts.full_run import (
    CORRESPONDENCE_ARTIFACTS_SCHEMA_VERSION,
)
from cog4d.io.artifacts import load_npy, safe_artifact_path, sha256_file
from cog4d.visualization.models import VisualizationStage

ContractT = TypeVar("ContractT", bound=JsonContract)


class VisualizationSourceError(ValueError):
    """Raised when a declared source artifact is missing or inconsistent."""


class ArtifactLoader:
    """Resolve only run-relative declared artifacts and verify their content."""

    def __init__(self, run_root: Path) -> None:
        lexical_root = run_root.expanduser()
        if lexical_root.is_symlink():
            raise VisualizationSourceError(
                f"run root must not be a symbolic link: {lexical_root}"
            )
        self.root = lexical_root.resolve()
        if not self.root.is_dir():
            raise VisualizationSourceError(f"run root is not a directory: {self.root}")

    @overload
    def root_file(self, name: str, *, required: Literal[True] = True) -> Path: ...

    @overload
    def root_file(
        self,
        name: str,
        *,
        required: Literal[False],
    ) -> Path | None: ...

    def root_file(self, name: str, *, required: bool = True) -> Path | None:
        """Return one lexical top-level file without following a symlink."""

        relative = Path(name)
        if not name or relative.is_absolute() or relative.name != name:
            raise VisualizationSourceError(
                f"root artifact must be a plain file name: {name}"
            )
        lexical_path = self.root / name
        if lexical_path.is_symlink():
            raise VisualizationSourceError(
                f"root artifact must not be a symbolic link: {name}"
            )
        if not lexical_path.exists():
            if required:
                raise VisualizationSourceError(f"missing root artifact: {name}")
            return None
        if not lexical_path.is_file():
            raise VisualizationSourceError(f"root artifact is not a file: {name}")
        try:
            resolved_path = safe_artifact_path(self.root, name)
        except ValueError as error:
            raise VisualizationSourceError(str(error)) from error
        if resolved_path != lexical_path:
            raise VisualizationSourceError(
                f"root artifact does not resolve lexically: {name}"
            )
        return lexical_path

    def path(
        self,
        artifact: FileArtifact | ArrayArtifact | PointCloudArtifact,
    ) -> Path:
        relative = Path(artifact.path)
        if relative.parent == Path("."):
            if artifact.path != relative.name:
                raise VisualizationSourceError(
                    "top-level artifact must use its lexical root file name: "
                    f"{artifact.path}"
                )
            path = self.root_file(relative.name)
        else:
            try:
                path = safe_artifact_path(self.root, artifact.path)
            except ValueError as error:
                raise VisualizationSourceError(str(error)) from error
            if path.parent == self.root:
                raise VisualizationSourceError(
                    "top-level artifact must use its lexical root file name: "
                    f"{artifact.path}"
                )
        if not path.is_file():
            raise VisualizationSourceError(f"missing artifact: {artifact.path}")
        if sha256_file(path) != artifact.sha256:
            raise VisualizationSourceError(f"artifact hash mismatch: {artifact.path}")
        if (
            isinstance(artifact, FileArtifact)
            and artifact.byte_count is not None
            and path.stat().st_size != artifact.byte_count
        ):
            raise VisualizationSourceError(
                f"artifact byte count mismatch: {artifact.path}"
            )
        return path

    def contract(self, artifact: FileArtifact, cls: type[ContractT]) -> ContractT:
        path = self.path(artifact)
        try:
            return cls.read_json(path)
        except (OSError, TypeError, ValueError) as error:
            raise VisualizationSourceError(
                f"invalid {cls.__name__} artifact {artifact.path}: {error}"
            ) from error

    def array(self, artifact: ArrayArtifact) -> NDArray[np.generic]:
        path = self.path(artifact)
        try:
            value = load_npy(path)
            expected_dtype = np.dtype(artifact.dtype)
        except (OSError, TypeError, ValueError) as error:
            raise VisualizationSourceError(
                f"invalid array artifact {artifact.path}: {error}"
            ) from error
        if value.shape != artifact.shape or value.dtype != expected_dtype:
            raise VisualizationSourceError(
                f"array declaration mismatch: {artifact.path}"
            )
        return value

    def image(self, artifact: FileArtifact) -> Image.Image:
        path = self.path(artifact)
        if not artifact.media_type.startswith("image/"):
            raise VisualizationSourceError(
                f"artifact is not declared as an image: {artifact.path}"
            )
        try:
            with Image.open(path) as image:
                return image.convert("RGB")
        except (OSError, ValueError) as error:
            raise VisualizationSourceError(
                f"invalid image artifact {artifact.path}: {error}"
            ) from error


@dataclass(frozen=True, slots=True)
class VisualizationSource:
    root: Path
    loader: ArtifactLoader
    run_manifest: RunManifest
    sequence: SequenceManifest
    queries: ObjectQueries
    decomposition: SceneDecompositionManifest
    geometry: GeometryManifest
    tracks: TrackManifest
    completion: CompletionManifest | None
    hypotheses: tuple[HypothesisArtifactRecord, ...]
    grounded_tracks: tuple[GroundedTrack, ...]
    full_scene: FullSceneManifest | None
    scene_exports: tuple[SceneExportRecord, ...]
    source_manifest_sha256: str
    warnings: tuple[str, ...] = ()


def _load_standalone_correspondence(
    *,
    loader: ArtifactLoader,
    sequence: SequenceManifest,
    tracks: TrackManifest,
) -> tuple[tuple[HypothesisArtifactRecord, ...], str]:
    """Load correspondence evidence without consulting later-stage artifacts."""

    from cog4d.visualization.validation import (
        accepted_hypothesis_records,
        mapping_records,
        validate_hypotheses,
    )

    correspondence_path = loader.root_file("correspondence_manifest.json")
    correspondence_sequence, correspondence_config, raw_hypotheses = mapping_records(
        correspondence_path,
        expected_schema=CORRESPONDENCE_ARTIFACTS_SCHEMA_VERSION,
        key="hypotheses",
        record_type=HypothesisArtifactRecord,
    )
    if correspondence_sequence != sequence.sequence_id:
        raise VisualizationSourceError(
            "correspondence and foundation target different sequences"
        )
    hypotheses, _ = accepted_hypothesis_records(
        tracks=tracks,
        records=tuple(raw_hypotheses),
    )
    if not hypotheses:
        raise VisualizationSourceError("run has no correspondence hypotheses")
    validate_hypotheses(
        loader=loader,
        sequence=sequence,
        tracks=tracks,
        records=hypotheses,
        config_hash=correspondence_config,
    )
    return hypotheses, sha256_file(correspondence_path)


def load_visualization_source(
    run_root: Path,
    *,
    stage: VisualizationStage,
) -> VisualizationSource:
    """Load only the artifact graph required by the requested debug stage."""

    from cog4d.visualization.validation import validate_foundation

    if stage not in {"all", "scene", "decomposition", "correspondence"}:
        raise VisualizationSourceError(f"unsupported visualization stage: {stage}")
    loader = ArtifactLoader(run_root)
    run_path = loader.root_file("run_manifest.json")
    try:
        run_manifest = RunManifest.read_json(run_path)
    except (OSError, TypeError, ValueError) as error:
        raise VisualizationSourceError(f"invalid run_manifest.json: {error}") from error
    sequence = loader.contract(run_manifest.sequence_manifest, SequenceManifest)
    queries = loader.contract(run_manifest.object_queries_manifest, ObjectQueries)
    if run_manifest.decomposition_manifest is None:
        raise VisualizationSourceError("run manifest has no scene decomposition")
    decomposition = loader.contract(
        run_manifest.decomposition_manifest,
        SceneDecompositionManifest,
    )
    geometry = loader.contract(decomposition.geometry_manifest, GeometryManifest)
    tracks = loader.contract(decomposition.track_manifest, TrackManifest)
    validate_foundation(
        run=run_manifest,
        sequence=sequence,
        queries=queries,
        decomposition=decomposition,
        geometry=geometry,
        tracks=tracks,
    )

    completion: CompletionManifest | None = None
    completion_warnings: tuple[str, ...] = ()
    if stage in {"all", "scene"} and run_manifest.completion_manifest is not None:
        try:
            completion = loader.contract(
                run_manifest.completion_manifest,
                CompletionManifest,
            )
            validate_foundation(
                run=run_manifest,
                sequence=sequence,
                queries=queries,
                decomposition=decomposition,
                geometry=geometry,
                tracks=tracks,
                completion=completion,
            )
        except (OSError, TypeError, ValueError) as error:
            completion_warnings = (
                f"completion artifacts unavailable: {error}",
            )

    foundation = VisualizationSource(
        root=loader.root,
        loader=loader,
        run_manifest=run_manifest,
        sequence=sequence,
        queries=queries,
        decomposition=decomposition,
        geometry=geometry,
        tracks=tracks,
        completion=completion,
        hypotheses=(),
        grounded_tracks=(),
        full_scene=None,
        scene_exports=(),
        source_manifest_sha256=sha256_file(run_path),
        warnings=completion_warnings,
    )
    if stage == "decomposition":
        return foundation

    if stage == "correspondence":
        hypotheses, source_digest = _load_standalone_correspondence(
            loader=loader,
            sequence=sequence,
            tracks=tracks,
        )
        return replace(
            foundation,
            hypotheses=hypotheses,
            source_manifest_sha256=source_digest,
        )

    full_error: str | None = None
    try:
        full_path = loader.root_file("full_run_manifest.json", required=False)
    except VisualizationSourceError as error:
        full_path = None
        full_error = str(error)
    if full_path is not None:
        from cog4d.visualization.full_source import (
            load_full_visualization_artifacts,
        )

        try:
            full = load_full_visualization_artifacts(
                loader=loader,
                full_path=full_path,
                run_path=run_path,
                run_manifest=run_manifest,
                sequence=sequence,
                tracks=tracks,
                decomposition=decomposition,
                completion=completion,
                stage=stage,
                prior_warnings=completion_warnings,
            )
        except (OSError, TypeError, ValueError) as error:
            full_error = str(error)
        else:
            return replace(
                foundation,
                hypotheses=full.hypotheses,
                grounded_tracks=full.grounded_tracks,
                full_scene=full.full_scene,
                scene_exports=full.scene_exports,
                source_manifest_sha256=full.source_manifest_sha256,
                warnings=full.warnings,
            )
    if full_error is None:
        full_error = "full_run_manifest.json is missing"

    try:
        hypotheses, source_digest = _load_standalone_correspondence(
            loader=loader,
            sequence=sequence,
            tracks=tracks,
        )
    except (OSError, TypeError, ValueError) as error:
        return replace(
            foundation,
            warnings=foundation.warnings
            + (
                f"terminal full-run artifacts unavailable: {full_error}",
                "standalone correspondence artifacts unavailable: "
                f"{error}; rendered scene decomposition only",
            ),
        )
    return replace(
        foundation,
        hypotheses=hypotheses,
        source_manifest_sha256=source_digest,
        warnings=foundation.warnings
        + (
            "terminal full-run artifacts unavailable: "
            f"{full_error}; rendered verified standalone correspondence only; "
            "grounding and scene composition were not rendered",
        ),
    )
