"""Preload SAM3D once, then serve ordered track-completion requests."""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
import traceback
from pathlib import Path

try:
    from .common import bootstrap_source, read_job, write_result
    from .sam3d_worker import load_inference_model, run_with_model
except ImportError:  # Direct execution by SourceRuntime.
    from common import bootstrap_source, read_job, write_result
    from sam3d_worker import load_inference_model, run_with_model

LOGGER = logging.getLogger(__name__)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--stop", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _arguments()
    model = None
    try:
        bootstrap = read_job(args.bootstrap)
        bootstrap_source(bootstrap)
        args.requests.mkdir(parents=True, exist_ok=True)
        args.results.mkdir(parents=True, exist_ok=True)
        model, inference_module_path = load_inference_model(bootstrap)
        write_result(args.ready, {"status": "ready"})
        while not args.stop.exists():
            request_paths = sorted(args.requests.glob("*.json"))
            if not request_paths:
                time.sleep(0.05)
                continue
            for request_path in request_paths:
                request_id = request_path.stem
                result_path = args.results / f"{request_id}.json"
                try:
                    request = read_job(request_path)
                    request_workspace = (
                        Path(str(bootstrap["workspace"])) / f"request_{request_id}"
                    )
                    request_workspace.mkdir(parents=True, exist_ok=True)
                    job = {
                        **bootstrap,
                        **request,
                        "workspace": str(request_workspace),
                    }
                    payload = run_with_model(
                        job,
                        model=model,
                        inference_module_path=inference_module_path,
                    )
                    write_result(result_path, {"status": "success", **payload})
                except BaseException as error:
                    LOGGER.exception("SAM3D service request failed")
                    write_result(
                        result_path,
                        {
                            "status": "failed",
                            "diagnostic_message": (
                                f"{type(error).__name__}: {error}"
                            ),
                            "traceback": traceback.format_exc(),
                        },
                    )
                finally:
                    request_path.unlink(missing_ok=True)
        return 0
    except BaseException as error:
        LOGGER.exception("SAM3D preload service failed")
        write_result(
            args.ready,
            {
                "status": "failed",
                "diagnostic_message": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            },
        )
        return 1
    finally:
        if model is not None:
            del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


if __name__ == "__main__":
    sys.exit(main())
