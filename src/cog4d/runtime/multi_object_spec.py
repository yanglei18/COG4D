"""Multi-Object launcher settings shared with the standalone GPU queue.

Keep this file standard-library only. The launcher stages a checksummed copy
beside the queue. The frozen worker manifests define the benchmark itself.
"""

from pathlib import Path
from typing import NamedTuple


class SceneProfile(NamedTuple):
    tag: str
    version: str
    config: str


# Preserve the launch order and dataset spelling from predict.sh. These are
# the foundation profiles in raw/start.sh, before the later matching stage.
_DEFAULT = SceneProfile("v1", ".", "full_reproducible_completion")
_RECOVERY = SceneProfile("recover", "recovery_v2", "full_reference_recovery")
_DENSE = SceneProfile("d12", "dense12", "full_low_memory")
PROFILES = {
    "multi_obj_ball": _DEFAULT,
    "ball": _RECOVERY,
    "pan": _RECOVERY,
    "box_spin": _DENSE,
    "multi_obj": _DENSE,
    "pyriamid_spin": _DENSE,
    "spin": _DENSE,
}
SCENES = tuple(PROFILES)
TRIALS = ("r1", "r2", "r3")
TRIAL_NUMBERS = range(1, len(TRIALS) + 1)


def scene_run(scene: str) -> str:
    return f"{scene}_{PROFILES[scene].tag}"


# Proposal and fit order are part of the published workload.
PROPOSALS = (
    "pan__pan",
    "multi_obj__book",
    "multi_obj_ball__book",
    "box_spin__box",
    "multi_obj_ball__box",
    "pyriamid_spin__box",
    "spin__box",
)
PROPOSAL_BATCHES = tuple(map(str, range(2, 10)))
RAW_MATCH_SLOTS = ("1", "9", "15", "2", "13")

# The solver produces 16 tracks and 1,944 poses before the evaluator selects
# its 1,939 object-frame keys. These counts serve different purposes.
PREDICTED_POSES = 1944
MATCH_SLOTS = range(16)
RENDERER = Path("goal46_20261216/shape/draw.so")
STATIC_DEPTH = Path("goal18_20261215/depth")
LIFT_INPUTS = Path("goal43_20261216/lift/inputs.json")


def match_stage(slot: int) -> str:
    """Mirror the worker's lineage/edges.json routes for partial fit recovery."""
    if slot not in MATCH_SLOTS:
        raise ValueError(f"Unknown match slot: {slot}")
    return "goal42_20261216" if slot == 10 else "goal41_20261216"
