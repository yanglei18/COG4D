"""End-to-end COG4D pipelines."""

from cog4d.pipeline.full import FullRunResult, run_full
from cog4d.pipeline.v1 import V1RunResult, run_v1

__all__ = ["FullRunResult", "V1RunResult", "run_full", "run_v1"]
