"""Dependency-light helpers shared by subprocess workers."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def parse_worker_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    return parser.parse_args()


def read_job(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("worker job must be a JSON object")
    return payload


def bootstrap_source(job: Mapping[str, Any]) -> Path:
    source_root = Path(str(job["source_root"])).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"source_root not found: {source_root}")
    declared = [source_root]
    for raw in job.get("python_paths", []):
        path = Path(str(raw)).resolve()
        if not path.exists():
            raise FileNotFoundError(f"declared Python path not found: {path}")
        declared.append(path)
    for path in reversed(declared):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    return source_root


def write_result(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def worker_main(run: Callable[[dict[str, Any]], Mapping[str, Any]]) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_worker_args()
    try:
        job = read_job(args.job)
        bootstrap_source(job)
        payload = dict(run(job))
        write_result(args.result, {"status": "success", **payload})
        return 0
    except BaseException as error:
        LOGGER.exception("Worker failed")
        write_result(
            args.result,
            {
                "status": "failed",
                "diagnostic_message": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            },
        )
        return 1
