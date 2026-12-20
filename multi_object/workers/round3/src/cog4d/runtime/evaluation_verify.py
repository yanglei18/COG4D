"""Terminal verifier for evaluation artifacts and macro-aggregation closure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cog4d.contracts import (
    AlignmentEstimate,
    EvaluationGroundTruthManifest,
    EvaluationResults,
    EvaluationRunManifest,
    FullRunManifest,
    FullSceneManifest,
    json_sha256,
)
from cog4d.contracts.evaluation import GT_SUPPORTED_PROTOCOL
from cog4d.evaluation.aggregation import aggregate_metrics
from cog4d.evaluation.artifacts import (
    load_metric_points,
    metric_artifacts,
    validate_metric_artifacts,
)
from cog4d.evaluation.geometry import (
    apply_similarity,
    estimate_paired_static_similarity,
    estimate_proper_similarity,
    sample_mesh_surface,
    stable_seed,
    surface_metrics,
)
from cog4d.io import load_json, safe_artifact_path
from cog4d.io.artifacts import sha256_file
from cog4d.runtime.verify import VerificationReport


def _alignment_close(left: AlignmentEstimate, right: AlignmentEstimate) -> bool:
    return bool(
        left.iterations == right.iterations
        and left.converged == right.converged
        and np.isclose(left.mean_distance, right.mean_distance, rtol=1e-12, atol=1e-15)
        and np.isclose(
            left.transform.scale, right.transform.scale, rtol=1e-12, atol=1e-15
        )
        and np.allclose(
            left.transform.rotation,
            right.transform.rotation,
            rtol=1e-12,
            atol=1e-15,
        )
        and np.allclose(
            left.transform.translation,
            right.transform.translation,
            rtol=1e-12,
            atol=1e-15,
        )
    )


def _artifact_errors(
    root: Path, manifest: EvaluationRunManifest
) -> tuple[int, list[str]]:
    errors: list[str] = []
    artifacts = [
        manifest.ground_truth_manifest,
        manifest.results,
        *(item.full_run_manifest for item in manifest.predictions),
        *(item.full_scene_manifest for item in manifest.predictions),
    ]
    if manifest.visibility_support is not None:
        artifacts.append(manifest.visibility_support)
    for artifact in artifacts:
        try:
            path = safe_artifact_path(root, artifact.path)
        except ValueError as error:
            errors.append(str(error))
            continue
        if not path.is_file():
            errors.append(f"missing evaluation artifact: {artifact.path}")
            continue
        if sha256_file(path) != artifact.sha256:
            errors.append(f"evaluation artifact hash mismatch: {artifact.path}")
        if (
            artifact.byte_count is not None
            and path.stat().st_size != artifact.byte_count
        ):
            errors.append(f"evaluation artifact byte count mismatch: {artifact.path}")
    return len(artifacts), errors


def _source_errors(
    root: Path,
    manifest: EvaluationRunManifest,
    gt: EvaluationGroundTruthManifest,
    results: EvaluationResults,
) -> list[str]:
    errors: list[str] = []
    if (
        gt.dataset_id != manifest.dataset_id
        or results.dataset_id != manifest.dataset_id
    ):
        errors.append("evaluation dataset identities disagree")
    if results.protocol != manifest.protocol:
        errors.append("evaluation results use a different protocol")
    if results.ground_truth_manifest_sha256 != manifest.ground_truth_manifest.sha256:
        errors.append("evaluation results reference a different GT manifest")
    expected_prediction_hashes = tuple(
        item.full_run_manifest.sha256 for item in manifest.predictions
    )
    if results.prediction_manifest_sha256s != expected_prediction_hashes:
        errors.append("evaluation results reference different prediction manifests")
    gt_ids = tuple(item.sequence_id for item in gt.sequences)
    prediction_ids = tuple(item.sequence_id for item in manifest.predictions)
    if set(gt_ids) != set(prediction_ids):
        errors.append("prediction inputs do not cover exactly the GT sequences")
    predictions_by_id = {item.sequence_id: item for item in manifest.predictions}
    alignments_by_id = {item.sequence_id: item for item in results.sequence_alignments}
    for sequence in gt.sequences:
        pairs = sequence.static_alignment_pairs
        if (manifest.protocol.sg_alignment_method is not None) != (pairs is not None):
            errors.append("SG paired method and static alignment pairs must agree")
        if pairs is not None:
            prediction = predictions_by_id.get(sequence.sequence_id)
            if (
                prediction is None
                or pairs.prediction_manifest_sha256
                != prediction.full_run_manifest.sha256
            ):
                errors.append(
                    "static alignment pairs reference a different prediction run"
                )
            alignment = alignments_by_id.get(sequence.sequence_id)
            if alignment is not None and (
                alignment.prediction_static_points.shape
                != (pairs.prediction_points.point_count, 3)
                or alignment.reference_static_points.shape
                != (pairs.reference_points.point_count, 3)
            ):
                errors.append("persisted static pair shapes differ from GT declaration")
    for record in manifest.predictions:
        try:
            full = FullRunManifest.read_json(
                safe_artifact_path(root, record.full_run_manifest.path)
            )
            scene = FullSceneManifest.read_json(
                safe_artifact_path(root, record.full_scene_manifest.path)
            )
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"invalid copied prediction contracts: {error}")
            continue
        if (
            full.sequence_id != record.sequence_id
            or scene.sequence_id != record.sequence_id
        ):
            errors.append("copied prediction identity differs from input record")
        if full.full_scene_manifest.sha256 != record.full_scene_manifest.sha256:
            errors.append("copied full scene differs from full-run provenance")
    return errors


def _result_closure_errors(
    gt: EvaluationGroundTruthManifest,
    results: EvaluationResults,
) -> list[str]:
    errors: list[str] = []
    supported = results.protocol.protocol_id == GT_SUPPORTED_PROTOCOL
    for item in results.observations:
        if (supported and item.status == "evaluated") != (item.visibility is not None):
            errors.append("observation visibility differs from evaluation protocol")
    expected: set[tuple[str, str, str, int, str]] = set()
    for sequence in gt.sequences:
        association = {
            item.object_id: item.predicted_track_uid for item in sequence.associations
        }
        for obj in sequence.objects:
            for observation in obj.observations:
                expected.add(
                    (
                        sequence.sequence_id,
                        obj.object_id,
                        association[obj.object_id],
                        observation.frame_index,
                        observation.frame_id,
                    )
                )
    actual = {
        (
            item.sequence_id,
            item.object_id,
            item.predicted_track_uid,
            item.frame_index,
            item.frame_id,
        )
        for item in results.observations
    }
    if len(actual) != len(results.observations) or actual != expected:
        errors.append("observation metrics do not close fixed GT associations")
    if tuple(results.observations) != tuple(
        sorted(
            results.observations,
            key=lambda item: (
                item.sequence_id,
                item.object_id,
                item.frame_index,
                item.frame_id,
            ),
        )
    ):
        errors.append("observation metrics are not in canonical order")
    try:
        tracks, sequences, dataset = aggregate_metrics(
            results.dataset_id, results.observations
        )
    except ValueError as error:
        errors.append(f"cannot recompute evaluation aggregates: {error}")
        return errors
    if tracks != results.tracks:
        errors.append("track metrics differ from observation macro-average")
    if sequences != results.sequences:
        errors.append("sequence metrics differ from track macro-average")
    if dataset != results.dataset:
        errors.append("dataset metrics differ from sequence macro-average")
    alignment_ids = tuple(item.sequence_id for item in results.sequence_alignments)
    if len(alignment_ids) != len(set(alignment_ids)) or set(alignment_ids) != {
        item.sequence_id for item in gt.sequences
    }:
        errors.append("SG static alignments do not cover exactly the GT sequences")
    return errors


def _numeric_closure_errors(
    root: Path,
    results: EvaluationResults,
    manifest: EvaluationRunManifest,
) -> list[str]:
    """Recompute every alignment and surface score from persisted metric inputs."""

    errors: list[str] = []
    protocol = results.protocol
    support = None
    scenes = {}
    if manifest.visibility_support is not None:
        from cog4d.evaluation.support import load_support
        from cog4d.evaluation.visibility_artifacts import bind_support

        try:
            support = load_support(
                safe_artifact_path(root, manifest.visibility_support.path)
            )
            gt = EvaluationGroundTruthManifest.read_json(
                safe_artifact_path(root, manifest.ground_truth_manifest.path)
            )
            bind_support(support, gt)
            for item in manifest.predictions:
                scenes[item.sequence_id] = FullSceneManifest.read_json(
                    safe_artifact_path(root, item.full_scene_manifest.path)
                )
        except (OSError, TypeError, ValueError, KeyError) as error:
            return [f"cannot verify visibility support: {error}"]
    static_by_sequence: dict[str, AlignmentEstimate] = {}
    for record in results.sequence_alignments:
        try:
            static_prediction = load_metric_points(
                root, record.prediction_static_points
            )
            static_reference = load_metric_points(root, record.reference_static_points)
            estimator = estimate_proper_similarity
            if protocol.sg_alignment_method is not None:
                if (
                    static_prediction.shape != static_reference.shape
                    or len(static_prediction) < 3
                ):
                    raise ValueError(
                        "static pairs require matching [N, 3] inputs, N >= 3"
                    )
                estimator = estimate_paired_static_similarity
            recomputed = estimator(
                static_prediction,
                static_reference,
                protocol,
                stable_seed(protocol.random_seed, f"{record.sequence_id}:static"),
            )
            if protocol.sg_alignment_method is not None and not recomputed.converged:
                raise ValueError("paired SG static alignment did not converge")
        except (OSError, TypeError, ValueError) as error:
            errors.append(
                f"cannot recompute SG static alignment for {record.sequence_id}: "
                f"{error}"
            )
            continue
        static_by_sequence[record.sequence_id] = recomputed
        if not _alignment_close(recomputed, record.static_alignment):
            errors.append(
                f"stored SG static alignment differs for {record.sequence_id}"
            )

    for observation in results.observations:
        identity = (
            f"{observation.sequence_id}/{observation.object_id}/{observation.frame_id}"
        )
        observation_prediction: NDArray[np.float64] | None
        try:
            reference = load_metric_points(root, observation.reference_points)
            observation_prediction = (
                None
                if observation.prediction_points is None
                else load_metric_points(root, observation.prediction_points)
            )
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"cannot load metric inputs for {identity}: {error}")
            continue
        if observation.status == "missing_prediction":
            if observation_prediction is not None:
                errors.append(f"missing prediction has metric geometry for {identity}")
            continue
        if observation_prediction is None:
            errors.append(f"present prediction lacks metric geometry for {identity}")
            continue
        try:
            oa_alignment = estimate_proper_similarity(
                observation_prediction,
                reference,
                protocol,
                stable_seed(
                    protocol.random_seed,
                    f"{observation.sequence_id}:{observation.object_id}:"
                    f"{observation.frame_id}:oa",
                ),
            )
        except ValueError as error:
            if observation.status != "alignment_failed":
                errors.append(
                    f"OA alignment unexpectedly fails for {identity}: {error}"
                )
            continue
        if observation.status == "alignment_failed":
            errors.append(f"OA alignment unexpectedly succeeds for {identity}")
            continue
        if observation.oa_alignment is None or not _alignment_close(
            oa_alignment, observation.oa_alignment
        ):
            errors.append(f"stored OA alignment differs for {identity}")
        static_alignment = static_by_sequence.get(observation.sequence_id)
        if static_alignment is None:
            errors.append(f"missing recomputed SG alignment for {identity}")
            continue
        if support is not None:
            from cog4d.evaluation.pipeline import _scene_object_points
            from cog4d.evaluation.visibility_artifacts import (
                checked_file,
                compare_visibility,
                supported_scores,
            )
            from cog4d.io.mesh import read_ascii_mesh_ply

            try:
                if observation.visibility is None:
                    raise ValueError("missing visibility artifact")
                report = load_json(checked_file(root, observation.visibility.to_dict()))
                track = next(
                    t
                    for t in scenes[observation.sequence_id].tracks
                    if t.track_uid == observation.predicted_track_uid
                )
                if (
                    report["canonical_mesh"]["sha256"]
                    != track.canonical_mesh.artifact.sha256
                ):
                    raise ValueError("visibility mesh differs from prediction")
                canonical, faces, _ = read_ascii_mesh_ply(
                    checked_file(root, report["canonical_mesh"])
                )
                grounded = next(
                    p
                    for p in track.trajectory.observations
                    if p.frame_index == observation.frame_index
                    and p.frame_id == observation.frame_id
                )
                pose = grounded.pose
                scale = track.shared_scale if grounded.scale is None else grounded.scale
                vertices = _scene_object_points(
                    canonical, scale, pose.rotation, pose.translation
                )
                samples = _scene_object_points(
                    sample_mesh_surface(
                        canonical,
                        faces,
                        protocol.surface_sample_count,
                        stable_seed(protocol.random_seed, f"{track.track_uid}:mesh"),
                    ),
                    scale,
                    pose.rotation,
                    pose.translation,
                )
                if not np.array_equal(samples, observation_prediction):
                    raise ValueError("visibility samples differ from prediction mesh")
                computed = supported_scores(
                    vertices=vertices,
                    faces=faces,
                    points=observation_prediction,
                    reference=reference,
                    oa_transform=oa_alignment.transform,
                    sg_transform=static_alignment.transform,
                    protocol=protocol,
                    support=support,
                    frame_index=observation.frame_index,
                    object_id=observation.object_id,
                )
                compare_visibility(
                    root,
                    observation.visibility,
                    computed,
                    manifest.visibility_support.sha256,
                )
                oa, sg = computed["oa"]["score"], computed["sg"]["score"]
            except (OSError, TypeError, ValueError, KeyError, StopIteration) as error:
                errors.append(f"cannot recompute visibility for {identity}: {error}")
                continue
        else:
            oa = surface_metrics(
                apply_similarity(observation_prediction, oa_alignment.transform),
                reference,
                protocol.oa_threshold_m,
                protocol.nn_chunk_size,
            )
            sg = surface_metrics(
                apply_similarity(observation_prediction, static_alignment.transform),
                reference,
                protocol.sg_threshold_m,
                protocol.nn_chunk_size,
            )
        if oa != observation.oa:
            errors.append(f"stored OA metrics differ for {identity}")
        if sg != observation.sg:
            errors.append(f"stored SG metrics differ for {identity}")
    return errors


def _marker_errors(root: Path, manifest: EvaluationRunManifest) -> list[str]:
    path = root / "evaluation_complete.json"
    if not path.is_file():
        return ["missing evaluation_complete.json"]
    expected = {
        "schema_version": "cog4d_evaluation_complete_v1",
        "status": "success",
        "dataset_id": manifest.dataset_id,
        "evaluation_manifest_sha256": sha256_file(root / "evaluation_manifest.json"),
        "sequence_count": len(manifest.predictions),
    }
    try:
        actual = load_json(path)
    except (OSError, ValueError) as error:
        return [f"invalid evaluation terminal marker: {error}"]
    return [] if actual == expected else ["evaluation terminal marker differs"]


def verify_evaluation(root: Path) -> VerificationReport:
    """Verify evaluation inputs, results, hierarchy, hashes, and terminal marker."""

    resolved = root.resolve()
    manifest_path = resolved / "evaluation_manifest.json"
    if not manifest_path.is_file():
        return VerificationReport("failed", 0, ("missing evaluation_manifest.json",))
    try:
        manifest = EvaluationRunManifest.read_json(manifest_path)
        gt = EvaluationGroundTruthManifest.read_json(
            safe_artifact_path(resolved, manifest.ground_truth_manifest.path)
        )
        results = EvaluationResults.read_json(
            safe_artifact_path(resolved, manifest.results.path)
        )
    except (OSError, TypeError, ValueError) as error:
        return VerificationReport(
            "failed", 0, (f"invalid evaluation manifest graph: {error}",)
        )
    errors: list[str] = []
    if manifest.config_hash != json_sha256(manifest.protocol):
        errors.append("evaluation config hash differs from protocol")
    checked, artifact_errors = _artifact_errors(resolved, manifest)
    errors.extend(artifact_errors)
    metric_checked, metric_errors = validate_metric_artifacts(
        resolved, metric_artifacts(results)
    )
    checked += metric_checked
    errors.extend(metric_errors)
    errors.extend(_source_errors(resolved, manifest, gt, results))
    errors.extend(_result_closure_errors(gt, results))
    if not artifact_errors and not metric_errors:
        errors.extend(_numeric_closure_errors(resolved, results, manifest))
    errors.extend(_marker_errors(resolved, manifest))
    return VerificationReport(
        "verified" if not errors else "failed",
        checked,
        tuple(errors),
    )
