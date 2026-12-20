"""Fail-closed OA/SG evaluation over verified COG4D full runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import (
    EvaluationGroundTruthManifest,
    EvaluationProtocol,
    EvaluationResults,
    EvaluationRunManifest,
    FullRunManifest,
    FullSceneManifest,
    ObservationEvaluation,
    PredictionInputRecord,
    SequenceAlignment,
    SurfaceMetrics,
    json_sha256,
)
from cog4d.contracts.evaluation import GT_SUPPORTED_PROTOCOL
from cog4d.evaluation.aggregation import aggregate_metrics
from cog4d.evaluation.artifacts import (
    copy_file,
    read_point_cloud,
    validate_gt_artifacts,
)
from cog4d.evaluation.geometry import (
    apply_similarity,
    deterministic_point_sample,
    estimate_paired_static_similarity,
    estimate_proper_similarity,
    sample_mesh_surface,
    stable_seed,
    surface_metrics,
)
from cog4d.io import (
    array_artifact,
    file_artifact,
    json_contract_artifact,
    safe_artifact_path,
)
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.io.mesh import read_ascii_mesh_ply, read_ascii_ply_vertices
from cog4d.runtime.full_verify import verify_full_run
from cog4d.runtime.verify import VerificationReport


@dataclass(frozen=True, slots=True)
class EvaluationRunResult:
    output_root: Path
    manifest: EvaluationRunManifest
    results: EvaluationResults
    verification: VerificationReport


@dataclass(frozen=True, slots=True)
class _Prediction:
    root: Path
    full_run: FullRunManifest
    scene: FullSceneManifest


def _read_prediction(run_root: Path) -> _Prediction:
    root = run_root.resolve()
    report = verify_full_run(root)
    if not report.ok:
        raise ValueError(
            f"prediction run is not verified: {root}: {'; '.join(report.errors)}"
        )
    full_run = FullRunManifest.read_json(root / "full_run_manifest.json")
    scene = FullSceneManifest.read_json(
        safe_artifact_path(root, full_run.full_scene_manifest.path)
    )
    if scene.sequence_id != full_run.sequence_id:
        raise ValueError("prediction full-run and scene identities differ")
    return _Prediction(root=root, full_run=full_run, scene=scene)


def _prediction_inputs(
    predictions: tuple[_Prediction, ...],
    output_root: Path,
) -> tuple[PredictionInputRecord, ...]:
    records: list[PredictionInputRecord] = []
    for prediction in predictions:
        prefix = Path("inputs") / "predictions" / prediction.full_run.sequence_id
        full_destination = output_root / prefix / "full_run_manifest.json"
        scene_destination = output_root / prefix / "full_scene_manifest.json"
        copy_file(prediction.root / "full_run_manifest.json", full_destination)
        copy_file(
            safe_artifact_path(
                prediction.root, prediction.full_run.full_scene_manifest.path
            ),
            scene_destination,
        )
        records.append(
            PredictionInputRecord(
                sequence_id=prediction.full_run.sequence_id,
                full_run_manifest=file_artifact(
                    output_root, full_destination, media_type="application/json"
                ),
                full_scene_manifest=file_artifact(
                    output_root, scene_destination, media_type="application/json"
                ),
            )
        )
    return tuple(records)


def _scene_object_points(
    canonical: np.ndarray,
    scale: float,
    rotation: object,
    translation: object,
) -> np.ndarray:
    rotation_array = np.asarray(rotation, dtype=np.float64)
    translation_array = np.asarray(translation, dtype=np.float64)
    return scale * (canonical @ rotation_array.T) + translation_array


def _evaluate_sequence(
    gt_root: Path,
    gt_sequence: object,
    prediction: _Prediction,
    protocol: EvaluationProtocol,
    output_root: Path,
    support: dict | None = None,
    support_sha256: str | None = None,
) -> tuple[tuple[ObservationEvaluation, ...], SequenceAlignment]:
    from cog4d.contracts import GroundTruthSequence

    if not isinstance(gt_sequence, GroundTruthSequence):
        raise TypeError("expected GroundTruthSequence")
    static_seed = stable_seed(protocol.random_seed, f"{gt_sequence.sequence_id}:static")
    sampled_predicted_static: NDArray[np.float32] | NDArray[np.float64]
    sampled_gt_static: NDArray[np.float32] | NDArray[np.float64]
    pairs = gt_sequence.static_alignment_pairs
    if (protocol.sg_alignment_method is not None) != (pairs is not None):
        raise ValueError("SG paired method and static alignment pairs must agree")
    if pairs is not None:
        if pairs.prediction_manifest_sha256 != sha256_file(
            prediction.root / "full_run_manifest.json"
        ):
            raise ValueError(
                "static alignment pairs reference a different prediction run"
            )
        sampled_predicted_static = read_point_cloud(gt_root, pairs.prediction_points)
        sampled_gt_static = read_point_cloud(gt_root, pairs.reference_points)
        static_alignment = estimate_paired_static_similarity(
            sampled_predicted_static, sampled_gt_static, protocol, static_seed
        )
        if not static_alignment.converged:
            raise ValueError("paired SG static alignment did not converge")
    else:
        predicted_static, _ = read_ascii_ply_vertices(
            safe_artifact_path(
                prediction.root, prediction.scene.observed_environment.path
            )
        )
        gt_static = read_point_cloud(gt_root, gt_sequence.static_anchor)
        sampled_predicted_static = deterministic_point_sample(
            predicted_static, protocol.surface_sample_count, static_seed
        )
        sampled_gt_static = deterministic_point_sample(
            gt_static, protocol.surface_sample_count, static_seed
        )
        static_alignment = estimate_proper_similarity(
            sampled_predicted_static,
            sampled_gt_static,
            protocol,
            static_seed,
        )
    static_prefix = f"metric_inputs/{gt_sequence.sequence_id}/static"
    alignment_record = SequenceAlignment(
        sequence_id=gt_sequence.sequence_id,
        static_alignment=static_alignment,
        prediction_static_points=array_artifact(
            output_root,
            f"{static_prefix}/prediction.npy",
            sampled_predicted_static,
        ),
        reference_static_points=array_artifact(
            output_root, f"{static_prefix}/reference.npy", sampled_gt_static
        ),
    )
    track_by_uid = {track.track_uid: track for track in prediction.scene.tracks}
    association_by_object = {
        item.object_id: item.predicted_track_uid for item in gt_sequence.associations
    }
    observations: list[ObservationEvaluation] = []
    canonical_samples: dict[str, np.ndarray] = {}
    for gt_object in gt_sequence.objects:
        track_uid = association_by_object[gt_object.object_id]
        track = track_by_uid.get(track_uid)
        if track is not None:
            mesh_path = safe_artifact_path(
                prediction.root, track.canonical_mesh.artifact.path
            )
            vertices, faces, _ = read_ascii_mesh_ply(mesh_path)
            canonical_samples[track_uid] = sample_mesh_surface(
                vertices,
                faces,
                protocol.surface_sample_count,
                stable_seed(protocol.random_seed, f"{track_uid}:mesh"),
            )
            if support is not None:
                copied_mesh = (
                    output_root
                    / "inputs"
                    / "predictions"
                    / gt_sequence.sequence_id
                    / "meshes"
                    / f"{track_uid}.ply"
                )
                copy_file(mesh_path, copied_mesh)
                canonical_artifact = file_artifact(
                    output_root, copied_mesh, media_type="application/x-ply"
                )
        grounded_by_frame = (
            {item.frame_index: item for item in track.trajectory.observations}
            if track is not None
            else {}
        )
        for gt_observation in gt_object.observations:
            metric_prefix = (
                f"metric_inputs/{gt_sequence.sequence_id}/{gt_object.object_id}/"
                f"{gt_observation.frame_id}"
            )
            gt_points = deterministic_point_sample(
                read_point_cloud(gt_root, gt_observation.point_cloud),
                protocol.surface_sample_count,
                stable_seed(
                    protocol.random_seed,
                    f"{gt_sequence.sequence_id}:{gt_object.object_id}:"
                    f"{gt_observation.frame_id}:gt",
                ),
            )
            reference_artifact = array_artifact(
                output_root, f"{metric_prefix}/reference.npy", gt_points
            )
            grounded = grounded_by_frame.get(gt_observation.frame_index)
            if track is None or grounded is None:
                observations.append(
                    ObservationEvaluation(
                        sequence_id=gt_sequence.sequence_id,
                        object_id=gt_object.object_id,
                        predicted_track_uid=track_uid,
                        frame_id=gt_observation.frame_id,
                        frame_index=gt_observation.frame_index,
                        status="missing_prediction",
                        oa=SurfaceMetrics.zero(),
                        sg=SurfaceMetrics.zero(),
                        oa_alignment=None,
                        reference_points=reference_artifact,
                        prediction_points=None,
                    )
                )
                continue
            if grounded.frame_id != gt_observation.frame_id:
                raise ValueError("fixed GT frame identity differs from grounded output")
            object_scale = (
                track.shared_scale if grounded.scale is None else grounded.scale
            )
            predicted_points = _scene_object_points(
                canonical_samples[track_uid],
                object_scale,
                grounded.pose.rotation,
                grounded.pose.translation,
            )
            prediction_artifact = array_artifact(
                output_root, f"{metric_prefix}/prediction.npy", predicted_points
            )
            try:
                oa_alignment = estimate_proper_similarity(
                    predicted_points,
                    gt_points,
                    protocol,
                    stable_seed(
                        protocol.random_seed,
                        f"{gt_sequence.sequence_id}:{gt_object.object_id}:"
                        f"{gt_observation.frame_id}:oa",
                    ),
                )
            except ValueError:
                observations.append(
                    ObservationEvaluation(
                        sequence_id=gt_sequence.sequence_id,
                        object_id=gt_object.object_id,
                        predicted_track_uid=track_uid,
                        frame_id=gt_observation.frame_id,
                        frame_index=gt_observation.frame_index,
                        status="alignment_failed",
                        oa=SurfaceMetrics.zero(),
                        sg=SurfaceMetrics.zero(),
                        oa_alignment=None,
                        reference_points=reference_artifact,
                        prediction_points=prediction_artifact,
                    )
                )
                continue
            oa_points = apply_similarity(predicted_points, oa_alignment.transform)
            sg_points = apply_similarity(predicted_points, static_alignment.transform)
            visibility_artifact = None
            oa_score = surface_metrics(
                oa_points, gt_points, protocol.oa_threshold_m, protocol.nn_chunk_size
            )
            sg_score = surface_metrics(
                sg_points, gt_points, protocol.sg_threshold_m, protocol.nn_chunk_size
            )
            if support is not None:
                from cog4d.evaluation.visibility_artifacts import (
                    persist_visibility,
                    supported_scores,
                )

                computed = supported_scores(
                    vertices=_scene_object_points(
                        vertices,
                        object_scale,
                        grounded.pose.rotation,
                        grounded.pose.translation,
                    ),
                    faces=faces,
                    points=predicted_points,
                    reference=gt_points,
                    oa_transform=oa_alignment.transform,
                    sg_transform=static_alignment.transform,
                    protocol=protocol,
                    support=support,
                    frame_index=gt_observation.frame_index,
                    object_id=gt_object.object_id,
                )
                oa_score, sg_score = computed["oa"]["score"], computed["sg"]["score"]
                visibility_artifact = persist_visibility(
                    output_root,
                    metric_prefix,
                    canonical_artifact,
                    computed,
                    str(support_sha256),
                )
            observations.append(
                ObservationEvaluation(
                    sequence_id=gt_sequence.sequence_id,
                    object_id=gt_object.object_id,
                    predicted_track_uid=track_uid,
                    frame_id=gt_observation.frame_id,
                    frame_index=gt_observation.frame_index,
                    status="evaluated",
                    oa=oa_score,
                    sg=sg_score,
                    oa_alignment=oa_alignment,
                    reference_points=reference_artifact,
                    prediction_points=prediction_artifact,
                    visibility=visibility_artifact,
                )
            )
    return tuple(observations), alignment_record


def evaluation_complete_payload(
    manifest: EvaluationRunManifest,
    manifest_sha256: str,
) -> dict[str, object]:
    return {
        "schema_version": "cog4d_evaluation_complete_v1",
        "status": "success",
        "dataset_id": manifest.dataset_id,
        "evaluation_manifest_sha256": manifest_sha256,
        "sequence_count": len(manifest.predictions),
    }


def evaluate_full_runs(
    *,
    run_roots: tuple[Path, ...],
    ground_truth_manifest_path: Path,
    output_root: Path,
    protocol: EvaluationProtocol,
    visibility_support_path: Path | None = None,
) -> EvaluationRunResult:
    """Evaluate verified full runs and atomically close the result provenance."""

    if not run_roots:
        raise ValueError("evaluate-full requires at least one prediction run")
    if (protocol.protocol_id == GT_SUPPORTED_PROTOCOL) != (
        visibility_support_path is not None
    ):
        raise ValueError("GT-supported protocol requires --visibility-support")
    gt_path = ground_truth_manifest_path.resolve()
    gt_root = gt_path.parent
    gt_manifest = EvaluationGroundTruthManifest.read_json(gt_path)
    validate_gt_artifacts(gt_manifest, gt_root)
    predictions = tuple(_read_prediction(path) for path in run_roots)
    prediction_by_sequence = {item.full_run.sequence_id: item for item in predictions}
    if len(prediction_by_sequence) != len(predictions):
        raise ValueError("prediction sequence IDs must be unique")
    gt_ids = {item.sequence_id for item in gt_manifest.sequences}
    if set(prediction_by_sequence) != gt_ids:
        raise ValueError("prediction runs must cover exactly the GT sequences")

    destination = output_root.resolve()
    if visibility_support_path is not None and destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    support, support_artifact = None, None
    if visibility_support_path is not None:
        from cog4d.evaluation.visibility_artifacts import copy_support

        support, support_artifact = copy_support(
            visibility_support_path, gt_manifest, destination
        )
    gt_copy = destination / "inputs" / "ground_truth_manifest.json"
    copy_file(gt_path, gt_copy)
    prediction_records = _prediction_inputs(predictions, destination)
    observations: list[ObservationEvaluation] = []
    alignments: list[SequenceAlignment] = []
    for gt_sequence in gt_manifest.sequences:
        sequence_observations, sequence_alignment = _evaluate_sequence(
            gt_root,
            gt_sequence,
            prediction_by_sequence[gt_sequence.sequence_id],
            protocol,
            destination,
            support,
            None if support_artifact is None else support_artifact.sha256,
        )
        observations.extend(sequence_observations)
        alignments.append(sequence_alignment)
    observation_tuple = tuple(
        sorted(
            observations,
            key=lambda item: (
                item.sequence_id,
                item.object_id,
                item.frame_index,
                item.frame_id,
            ),
        )
    )
    tracks, sequences, dataset = aggregate_metrics(
        gt_manifest.dataset_id, observation_tuple
    )
    results = EvaluationResults(
        dataset_id=gt_manifest.dataset_id,
        protocol=protocol,
        observations=observation_tuple,
        tracks=tracks,
        sequences=sequences,
        sequence_alignments=tuple(alignments),
        dataset=dataset,
        ground_truth_manifest_sha256=sha256_file(gt_path),
        prediction_manifest_sha256s=tuple(
            sha256_file(item.root / "full_run_manifest.json") for item in predictions
        ),
    )
    results_artifact = json_contract_artifact(
        destination, "evaluation_results.json", results
    )
    manifest = EvaluationRunManifest(
        dataset_id=gt_manifest.dataset_id,
        protocol=protocol,
        config_hash=json_sha256(protocol),
        ground_truth_manifest=file_artifact(
            destination, gt_copy, media_type="application/json"
        ),
        predictions=prediction_records,
        results=results_artifact,
        visibility_support=support_artifact,
    )
    manifest.write_json(destination / "evaluation_manifest.json")
    atomic_write_json(
        destination / "evaluation_complete.json",
        evaluation_complete_payload(
            manifest, sha256_file(destination / "evaluation_manifest.json")
        ),
    )
    from cog4d.runtime.evaluation_verify import verify_evaluation

    verification = verify_evaluation(destination)
    if not verification.ok:
        raise RuntimeError(
            "evaluation artifact closure failed: " + "; ".join(verification.errors)
        )
    return EvaluationRunResult(destination, manifest, results, verification)
