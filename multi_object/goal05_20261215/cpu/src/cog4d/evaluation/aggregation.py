"""Independent observation-to-dataset macro aggregation for OA and SG."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from cog4d.contracts import (
    DatasetEvaluation,
    ObservationEvaluation,
    SequenceEvaluation,
    SurfaceMetrics,
    TrackEvaluation,
)


def mean_metrics(values: Iterable[SurfaceMetrics]) -> SurfaceMetrics:
    items = tuple(values)
    if not items:
        raise ValueError("cannot aggregate an empty metric collection")
    return SurfaceMetrics(
        precision=float(np.mean([item.precision for item in items])),
        recall=float(np.mean([item.recall for item in items])),
        fscore=float(np.mean([item.fscore for item in items])),
    )


def aggregate_metrics(
    dataset_id: str,
    observations: tuple[ObservationEvaluation, ...],
) -> tuple[
    tuple[TrackEvaluation, ...],
    tuple[SequenceEvaluation, ...],
    DatasetEvaluation,
]:
    """Macro-average each metric independently at every hierarchy level."""

    by_track: dict[tuple[str, str, str], list[ObservationEvaluation]] = defaultdict(
        list
    )
    for observation in observations:
        key = (
            observation.sequence_id,
            observation.object_id,
            observation.predicted_track_uid,
        )
        by_track[key].append(observation)
    tracks = tuple(
        TrackEvaluation(
            sequence_id=sequence_id,
            object_id=object_id,
            predicted_track_uid=track_uid,
            observation_count=len(items),
            oa=mean_metrics(item.oa for item in items),
            sg=mean_metrics(item.sg for item in items),
        )
        for (sequence_id, object_id, track_uid), items in sorted(by_track.items())
    )
    by_sequence: dict[str, list[TrackEvaluation]] = defaultdict(list)
    for track in tracks:
        by_sequence[track.sequence_id].append(track)
    sequences = tuple(
        SequenceEvaluation(
            sequence_id=sequence_id,
            track_count=len(items),
            oa=mean_metrics(item.oa for item in items),
            sg=mean_metrics(item.sg for item in items),
        )
        for sequence_id, items in sorted(by_sequence.items())
    )
    dataset = DatasetEvaluation(
        dataset_id=dataset_id,
        sequence_count=len(sequences),
        oa=mean_metrics(item.oa for item in sequences),
        sg=mean_metrics(item.sg for item in sequences),
    )
    return tracks, sequences, dataset
