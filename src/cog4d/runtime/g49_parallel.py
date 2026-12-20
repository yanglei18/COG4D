"""Queue independent G49-A jobs inside the isolated prediction environment."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from types import FrameType

if __package__:
    from . import multi_object_spec as spec
else:  # Executed directly by the isolated worker interpreter.
    import multi_object_spec as spec

SCENES = spec.SCENES
PROPOSALS = spec.PROPOSALS
GIB = 1 << 30
# Admission estimates for simultaneous geometry, tracking and completion workers.
PAIR_BYTES = 48 * GIB
RESERVE_BYTES = 16 * GIB
FITS = {"raw-match": "raw-fit", "anchor-match": "anchor-fit", "match": "direct"}


def _shards(stage: str) -> tuple[str, ...]:
    if stage in ("proposals", "anchors"):
        batches = spec.PROPOSAL_BATCHES
        return PROPOSALS + batches if stage == "proposals" else batches
    if stage == "raw-match":
        return spec.RAW_MATCH_SLOTS
    if stage in FITS:
        return tuple(map(str, spec.MATCH_SLOTS))
    raise ValueError(f"Unknown stage {stage}")


def _queue(trial: Path, stage: str) -> deque[str]:
    """Prioritize longer tracks without renumbering slots or changing seeds."""
    slots = _shards(stage)
    manifest = trial / "goal19_20261215/rebuild/verified.json"
    if stage in FITS and manifest.is_file():
        rows = json.loads(manifest.read_bytes()).get("rows", [])
        counts = {
            str(row["index"]): len(row["support"])
            for row in rows
            if "index" in row and row.get("support") is not None
        }
        # A partial manifest cannot reliably rank all jobs in this stage.
        if counts.keys() >= set(slots):
            return deque(sorted(slots, key=counts.__getitem__, reverse=True))
    return deque(slots)


def _commands(stage: str, trial: Path, slot: str, gpu: str) -> list[list[str]]:
    if stage == "anchors":
        return [["bash", "raw/anchors.sh", str(trial), gpu, slot]]
    if stage == "proposals":
        group = "g06" if slot in PROPOSALS else "g14"
        return [["bash", "raw/proposals.sh", str(trial), group, gpu, slot]]
    launcher = "lineage/parallel_downstream.py"
    if not Path(launcher).is_file():
        launcher = "lineage/downstream.py"
    prefix = [sys.executable, "-Bu", launcher, str(trial)]
    return [
        [*prefix, stage, "--slot", slot, "--gpu", gpu],
        [*prefix, FITS[stage], "--slot", slot],
    ]


def _ready(gpu: str) -> bool:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    index, memory, usage = map(int, output.strip().split(","))
    if index != int(gpu):
        raise RuntimeError(f"Incorrect GPU inventory for {gpu}")
    return memory <= 300 and usage <= 5


def dispatch(trial: Path, gpus: str, stage: str) -> None:
    """Use one card per shard and keep the fit paired with its own match."""
    from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

    def execute(slot: str, gpu: str) -> None:
        print(f"{time.ctime()} {stage} slot={slot} GPU={gpu}", flush=True)
        for command in _commands(stage, trial, slot, gpu):
            subprocess.run(command, check=True)

    slots = _queue(trial, stage)
    free = deque(i for pair in _pairs(gpus) for i in pair)
    # Each launch reserves its memory before the model has allocated it.
    # High-resolution SAM 3D mesh decoding can exceed 16 GiB of anonymous
    # memory per process even when its GPU still has plenty of free VRAM.
    budget = (20 if stage in ("proposals", "anchors") else 16) * GIB
    reserve = RESERVE_BYTES + 6 * GIB
    limit = min(len(free), (_available() - reserve) // budget)
    print(f"G49-A {stage} max concurrent workers: {limit}", flush=True)
    if limit < 1:
        raise RuntimeError(f"Insufficient host RAM for {stage}")
    idle = 0
    active: dict[Future[None], str] = {}
    with ThreadPoolExecutor(max_workers=limit) as pool:
        while slots or active:
            available = _available() - reserve
            for _ in range(len(free)):
                if not slots or len(active) >= limit or available < budget:
                    break
                gpu = free.popleft()
                if not _ready(gpu):
                    free.append(gpu)
                    continue
                active[pool.submit(execute, slots.popleft(), gpu)] = gpu
                available -= budget
            if active:
                idle = 0
                finished, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                for task in finished:
                    task.result()
                    free.append(active.pop(task))
            elif slots:
                idle += 1
                if idle > 30:
                    raise RuntimeError("No idle GPU or insufficient host RAM")
                time.sleep(2)


def _available() -> int:
    with Path("/proc/meminfo").open() as status:
        for line in status:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("Missing MemAvailable in /proc/meminfo")


def _pairs(gpus: str) -> list[tuple[str, str]]:
    ids = gpus.split(",")
    if (
        len(ids) % 2
        or len(ids) != len(set(ids))
        or any(len(i) != 1 or i not in "0123456789" for i in ids)
    ):
        raise ValueError("Expected disjoint pairs of single-digit GPU indices")
    return [(ids[i], ids[i + 1]) for i in range(0, len(ids), 2)]


def _stop(children: list[subprocess.Popen[bytes]]) -> None:
    # Each Bash driver owns a separate session, including its model workers.
    for child in children:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    for child in children:
        with suppress(subprocess.TimeoutExpired):
            child.wait(timeout=max(0.0, deadline - time.monotonic()))
    for child in children:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def _front_queue(trial: Path, completed: tuple[str, ...], limit: int) -> deque[str]:
    pending = [scene for scene in SCENES if scene not in completed]
    # Use the frozen input counts. The trial's own index can be partial on resume.
    # Start long sequences early, preserving benchmark order for equal lengths.
    if 1 < limit < len(pending):
        index = trial.resolve().parent.parent / "round3/seven.json"
        if index.is_file():
            scenes = json.loads(index.read_bytes())["scenes"]
            pending.sort(key=lambda scene: scenes[scene]["frames"], reverse=True)
    return deque(pending)


def run(trial: Path, gpus: str, jobs: int, completed: tuple[str, ...] = ()) -> int:
    if not trial.is_dir():
        raise ValueError(f"Expected an existing trial directory: {trial}")
    free = deque(_pairs(gpus))
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    initial = _available()
    # Reserve the full budget up front. New processes have negligible RSS
    # before loading weights, so repeated samples alone would oversubscribe.
    limit = min(jobs, len(free), (initial - RESERVE_BYTES) // PAIR_BYTES)
    print(
        f"G49-A MemAvailable={initial / GIB:.1f} GiB, slots={max(0, limit)}", flush=True
    )
    pending = _front_queue(trial, completed, limit)
    idle_retries = 0
    running: dict[subprocess.Popen[bytes], tuple[str, tuple[str, str]]] = {}
    interrupted = 0

    def cancel(signum: int, frame: FrameType | None) -> None:
        nonlocal interrupted
        interrupted = signum

    handlers = {
        sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        while pending or running:
            if interrupted:
                return 128 + interrupted
            for child, (scene, pair) in list(running.items()):
                code = child.poll()
                if code is None:
                    continue
                del running[child]
                if code:
                    print(f"G49-A {scene} on {pair} failed: {code}", file=sys.stderr)
                    return code if code > 0 else 128 - code
                free.append(pair)
            reserved = RESERVE_BYTES
            while pending and not interrupted and len(running) < limit:
                if _available() < PAIR_BYTES + reserved:
                    break
                scene = pending.popleft()
                pair = free.popleft()
                print(f"G49-A {scene} GPUs {pair[0]},{pair[1]}", flush=True)
                child = subprocess.Popen(
                    ["bash", "raw/start.sh", str(trial.resolve()), *pair, scene],
                    start_new_session=True,
                )
                running[child] = scene, pair
                reserved += PAIR_BYTES
            if running:
                idle_retries = 0
                time.sleep(1)
            elif pending and not interrupted:
                if limit < 1 or idle_retries >= 6:
                    raise RuntimeError(
                        "G49-A needs at least 64 GiB MemAvailable per launch"
                    )
                idle_retries += 1
                time.sleep(5)
        return 0
    finally:
        if running:
            _stop(list(running))
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def release_pairs(trial: Path) -> None:
    """Release front-end matches after their last consumer (base poses)."""
    if os.environ.get("COG4D_KEEP_INTERMEDIATES") != "0":
        return
    if trial.name not in spec.TRIALS or trial.is_symlink():
        raise ValueError("Invalid match workspace")
    trial = trial.resolve(strict=True)
    if not (trial.parent.parent / ".compact").is_file():
        raise ValueError("Missing compact run marker")
    for step in ("matches7", "matches8", "retry", "poses", "scale"):
        receipt = trial / "steps" / f"{step}.ok"
        if (
            receipt.resolve() != receipt
            or not receipt.is_file()
            or not receipt.stat().st_size
        ):
            raise ValueError(f"Missing match consumer receipt: {step}")
    # geometry/match.sh links the same tree into both locations. The later
    # lift stage still needs its own, separate observation pixels.
    scenes = json.loads((trial / "round3/seven.json").read_bytes())["scenes"]
    bases = [trial / "round5/shape/bottle"]
    for scene in SCENES:
        name = scenes[scene]["run"]
        if name != spec.scene_run(scene):
            raise ValueError(f"Unexpected match folder: {name}")
        bases.append(trial / "round3/runs" / name)
    folders = [
        base / part / "correspondences"
        for base in bases
        for part in ("run", "full/run")
    ]
    if any(path.resolve() != path for path in folders):
        raise ValueError("Unsafe correspondence directory")
    for path in folders:
        if path.is_dir():
            shutil.rmtree(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, choices=spec.TRIALS)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--completed", nargs="+", choices=SCENES, default=())
    parser.add_argument(
        "--stage",
        choices=("front", "proposals", "anchors", "release-pairs", *FITS),
        default="front",
    )
    args = parser.parse_args()
    try:
        if args.stage == "front":
            return run(Path(args.trial), args.gpus, args.jobs, tuple(args.completed))
        if args.stage == "release-pairs":
            release_pairs(Path(args.trial))
            return 0
        dispatch(Path(args.trial), args.gpus, args.stage)
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
