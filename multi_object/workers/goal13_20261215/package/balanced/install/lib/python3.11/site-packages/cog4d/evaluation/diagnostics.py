"""Read-only OA checks on saved results. No geometry or optimizer is required."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from cog4d.contracts import EvaluationResults
from cog4d.evaluation.alignment_probe import guarded_object_fit
from cog4d.evaluation.artifacts import load_metric_points, validate_metric_artifacts
from cog4d.evaluation.geometry import (
    apply_similarity,
    estimate_proper_similarity,
    stable_seed,
    surface_metrics,
)
from cog4d.evaluation.registration_check import check_registration, reference_spread


def trace_oa(
    results: EvaluationResults, root: Path, *, cross_check: bool = False,
) -> list[dict[str, object]]:
    """Replay the saved ICP input samples, without changing the reported metrics."""
    rows: list[dict[str, object]] = []
    for obs in results.observations:
        if obs.status != "evaluated" or obs.oa_alignment is None:
            continue
        prediction = obs.prediction_points
        if prediction is None:
            raise ValueError("evaluated observation is missing prediction points")
        _, errors = validate_metric_artifacts(root, (prediction, obs.reference_points))
        if errors:
            raise ValueError("; ".join(errors))
        identity = f"{obs.sequence_id}:{obs.object_id}:{obs.frame_id}:oa"
        steps: list[dict[str, float]] = []
        x = load_metric_points(root, prediction)
        y = load_metric_points(root, obs.reference_points)
        protocol = results.protocol
        seed = stable_seed(protocol.random_seed, identity)
        replay = estimate_proper_similarity(x, y, protocol, seed, trace=steps)
        row: dict[str, object] = {
            "sequence_id": obs.sequence_id,
            "object_id": obs.object_id,
            "frame_id": obs.frame_id,
            "initial_and_updates": steps,
            "converged": replay.converged,
            "scale_delta_vs_saved": replay.transform.scale
            - obs.oa_alignment.transform.scale,
            "iterations_delta_vs_saved": (
                replay.iterations - obs.oa_alignment.iterations
            ),
        }
        if cross_check:
            try:
                raw, guard = guarded_object_fit(x, y, protocol, seed)
                if raw != replay:
                    raise ValueError("Unmodified alignment replay mismatch")
                row["scale_guard_diagnostic_only"] = {
                    "triggered": raw != guard,
                    "fit": guard.to_dict(),
                    "coverage": surface_metrics(
                        apply_similarity(x, guard.transform), y,
                        protocol.oa_threshold_m, protocol.nn_chunk_size,
                    ).to_dict(),
                }
            except ValueError as error:
                row["guard_error"] = str(error)
            try:
                row["reference_spread"] = reference_spread(y)
                transform, detail = check_registration(x, y, protocol, seed)
                distances = surface_metrics(
                    apply_similarity(x, transform), y,
                    protocol.oa_threshold_m, protocol.nn_chunk_size,
                )
                row["bidirectional_diagnostic_only"] = {
                    **detail,
                    "coverage": distances.to_dict(),
                    "scale_over_initial": transform.scale / steps[0]["scale"],
                }
            except ValueError as error:
                row["cross_check_error"] = str(error)
        rows.append(row)
    return rows


def diagnose_oa(
    results: EvaluationResults, *, scale_ratio: float = 0.5, recall_floor: float = 0.5
) -> dict[str, object]:
    """Report every observation, including failures, without recomputing scores.

    Compare scales within each sequence/object/track, including unconverged fits.
    A low ratio suggests shrinkage, not proof of an ICP failure. The static
    transform provides independent context, not a required object scale.
    Low recall measures uncovered reference samples, not missing mesh faces.
    """
    if not 0 < scale_ratio < 1 or not 0 <= recall_floor <= 1:
        raise ValueError("scale_ratio must be in (0, 1), recall_floor in [0, 1]")
    static = {
        item.sequence_id: item.static_alignment for item in results.sequence_alignments
    }
    scales: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for obs in results.observations:
        if obs.status == "evaluated" and obs.oa_alignment is not None:
            key = (obs.sequence_id, obs.object_id, obs.predicted_track_uid)
            scales[key].append(obs.oa_alignment.transform.scale)
    medians = {key: median(values) for key, values in scales.items()}

    counts: Counter[str] = Counter()
    rows = []
    for obs in results.observations:
        key = (obs.sequence_id, obs.object_id, obs.predicted_track_uid)
        fit = obs.oa_alignment
        scene = static.get(obs.sequence_id)
        flags = []
        relative = None
        relative_static = None
        if obs.status != "evaluated":
            flags.append(obs.status)
        elif fit is not None:
            relative = fit.transform.scale / medians[key]
            if scene is not None:
                relative_static = fit.transform.scale / scene.transform.scale
            if not fit.converged:
                flags.append("not_converged")
            if relative < scale_ratio:
                flags.append("possible_scale_collapse")
            if obs.oa.recall < recall_floor:
                flags.append("low_reference_coverage")
        counts.update(flags)
        row = {
            "sequence_id": obs.sequence_id,
            "object_id": obs.object_id,
            "predicted_track_uid": obs.predicted_track_uid,
            "frame_id": obs.frame_id,
            "frame_index": obs.frame_index,
            "status": obs.status,
            "oa": obs.oa.to_dict(),
            "sg": obs.sg.to_dict(),
            "oa_alignment": fit.to_dict() if fit else None,
            "track_fit_count": len(scales[key]),
            "track_median_scale": medians.get(key),
            "scale_over_track_median": relative,
            "scale_over_static": relative_static,
            "flags": flags,
        }
        rows.append(row)
    return {
        "dataset_id": results.dataset_id,
        "protocol": results.protocol.to_dict(),
        "diagnostic_thresholds": {
            "scale_over_track_median_below": scale_ratio,
            "oa_recall_below": recall_floor,
        },
        "static_alignments": {k: v.to_dict() for k, v in static.items()},
        "unconverged_static_sequences": sorted(
            k for k, v in static.items() if not v.converged
        ),
        "status_counts": dict(Counter(o.status for o in results.observations)),
        "flag_counts": dict(counts),
        "observations": rows,
    }
