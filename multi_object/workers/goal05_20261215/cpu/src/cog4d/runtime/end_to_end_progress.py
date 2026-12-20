"""Human-readable progress and auditable timings for the unified runner."""

from __future__ import annotations

import logging
import math
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TextIO

PROGRESS_LOGGER_NAME = "cog4d.end_to_end_progress"
_SCHEMA_VERSION = "cog4d_end_to_end_timings_v1"
_LOGGER = logging.getLogger(PROGRESS_LOGGER_NAME)


@dataclass(frozen=True, slots=True)
class EndToEndStage:
    """One canonical stage in the image-and-prompt workflow."""

    name: str
    label: str


END_TO_END_STAGES: tuple[EndToEndStage, ...] = (
    EndToEndStage("prepare_inputs", "Preparing inputs"),
    EndToEndStage("preflight", "Checking models and assets"),
    EndToEndStage("run_full", "Running COG4D reconstruction"),
    EndToEndStage("verify_pilot", "Verifying reconstructed artifacts"),
    EndToEndStage("visualization", "Generating visualizations"),
    EndToEndStage("video", "Exporting MP4"),
    EndToEndStage("frame_count_closure", "Checking frame-count closure"),
    EndToEndStage("publish", "Publishing manifests"),
)


@dataclass(frozen=True, slots=True)
class _StageTiming:
    index: int
    total: int
    name: str
    label: str
    status: str
    duration_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "total": self.total,
            "name": self.name,
            "label": self.label,
            "status": self.status,
            "duration_seconds": self.duration_seconds,
        }


def configure_progress_logging(stream: TextIO | None = None) -> None:
    """Configure the dedicated progress logger without polluting stdout."""

    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _LOGGER.handlers.clear()
    _LOGGER.addHandler(handler)
    _LOGGER.setLevel(logging.INFO)
    _LOGGER.propagate = False


def _log_progress(message: str) -> None:
    _LOGGER.info(message)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class EndToEndProgress:
    """Track ordered stages with a monotonic clock and optional live output."""

    def __init__(
        self,
        *,
        sequence_id: str,
        clock: Callable[[], float] = time.perf_counter,
        emit: Callable[[str], None] = _log_progress,
    ) -> None:
        self._sequence_id = sequence_id
        self._clock = clock
        self._emit = emit
        self._records: list[_StageTiming] = []
        self._failed_stage: str | None = None
        self._failure: dict[str, str] | None = None
        self._status = "running"
        self._latest_clock: float | None = None
        self._workflow_started = self._read_clock()
        self._workflow_finished: float | None = None
        self._started_at = _utc_now()
        self._finished_at: str | None = None

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure the next expected stage and preserve its failure identity."""

        if self._status != "running":
            raise RuntimeError(f"progress is already {self._status}")
        index = len(self._records)
        if index >= len(END_TO_END_STAGES):
            raise RuntimeError("all end-to-end stages have already run")
        expected = END_TO_END_STAGES[index]
        if name != expected.name:
            raise RuntimeError(f"expected {expected.name}, got {name}")

        total = len(END_TO_END_STAGES)
        started = self._read_clock()
        self._emit(f"[{index + 1}/{total}] {expected.label} ...")
        try:
            yield
        except BaseException as error:
            duration = self._elapsed(started)
            self._records.append(
                _StageTiming(
                    index=index + 1,
                    total=total,
                    name=name,
                    label=expected.label,
                    status="failed",
                    duration_seconds=duration,
                )
            )
            self._failed_stage = name
            self._failure = {
                "type": type(error).__name__,
                "message": str(error),
            }
            self._emit(
                f"[{index + 1}/{total}] {expected.label} ... "
                f"failed ({duration:.3f} s): {error}"
            )
            raise
        else:
            duration = self._elapsed(started)
            self._records.append(
                _StageTiming(
                    index=index + 1,
                    total=total,
                    name=name,
                    label=expected.label,
                    status="success",
                    duration_seconds=duration,
                )
            )
            self._emit(
                f"[{index + 1}/{total}] {expected.label} ... done ({duration:.3f} s)"
            )

    def finish_success(self) -> dict[str, object]:
        """Close a fully completed workflow and return its JSON-safe report."""

        expected = [stage.name for stage in END_TO_END_STAGES]
        completed = [
            record.name for record in self._records if record.status == "success"
        ]
        if completed != expected or self._failed_stage is not None:
            raise RuntimeError("cannot mark an incomplete workflow as successful")
        self._status = "success"
        self._workflow_finished = self._read_clock()
        self._finished_at = _utc_now()
        return self._snapshot()

    def announce_success(self) -> None:
        """Emit the terminal success line after all success artifacts exist."""

        if self._status != "success":
            raise RuntimeError("cannot announce a workflow that is not successful")
        total_duration = self._total_duration()
        self._emit(
            f"COG4D completed successfully. Total runtime: {total_duration:.3f} s"
        )

    def finish_failure(self, stage: str, error: BaseException) -> dict[str, object]:
        """Close a failed workflow without hiding the original exception."""

        stage_names = {item.name for item in END_TO_END_STAGES}
        if stage not in stage_names:
            raise ValueError(f"unknown end-to-end stage: {stage}")
        if self._failed_stage is None:
            if self._records and self._records[-1].name == stage:
                self._records[-1] = replace(self._records[-1], status="failed")
            self._failed_stage = stage
            self._failure = {
                "type": type(error).__name__,
                "message": str(error),
            }
        self._status = "failed"
        self._workflow_finished = self._read_clock()
        self._finished_at = _utc_now()
        report = self._snapshot()
        total_duration = self._total_duration()
        self._emit(
            f"COG4D failed during {self._failed_stage} after "
            f"{total_duration:.3f} s: {error}"
        )
        return report

    def snapshot(self) -> dict[str, object]:
        """Return the current durable checkpoint without closing the workflow."""

        return self._snapshot()

    def _read_clock(self) -> float:
        value = self._clock()
        if isinstance(value, bool):
            raise RuntimeError("monotonic clock returned a boolean")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise RuntimeError("monotonic clock returned a non-finite value")
        if self._latest_clock is not None and numeric < self._latest_clock:
            raise RuntimeError("monotonic clock moved backwards")
        self._latest_clock = numeric
        return numeric

    def _elapsed(self, started: float) -> float:
        duration = self._read_clock() - started
        return duration

    def _total_duration(self) -> float:
        finished = self._workflow_finished
        latest = self._latest_clock
        endpoint = finished if finished is not None else latest
        if endpoint is None:
            return 0.0
        return endpoint - self._workflow_started

    def _snapshot(self) -> dict[str, object]:
        successful = [
            record.name for record in self._records if record.status == "success"
        ]
        measured_duration = sum(record.duration_seconds for record in self._records)
        return {
            "schema_version": _SCHEMA_VERSION,
            "status": self._status,
            "sequence_id": self._sequence_id,
            "started_at_utc": self._started_at,
            "finished_at_utc": self._finished_at,
            "completed_stages": successful,
            "failed_stage": self._failed_stage,
            "total_duration_seconds": self._total_duration(),
            "measured_stage_duration_seconds": measured_duration,
            "stages": [record.to_dict() for record in self._records],
            "error": self._failure,
        }


__all__ = [
    "END_TO_END_STAGES",
    "PROGRESS_LOGGER_NAME",
    "EndToEndProgress",
    "EndToEndStage",
    "configure_progress_logging",
]
