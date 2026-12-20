"""Smoke-test standalone scoring using only the files in a clean checkout."""

import ctypes
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKERS = ROOT / "multi_object/workers"


def test_frozen_surface_scores() -> None:
    # Import contracts from the worker wheel in isolation from the installed CLI.
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", """
import json, sys
from pathlib import Path
import numpy as np

wheel, = Path("goal22_20261215/package").glob("*.whl")
sys.path[:0] = [str(wheel), "goal39_20261216/testfast"]
import fast
from cog4d.contracts import EvaluationProtocol

cfg = json.loads(Path("goal50_20261216/frozen.json").read_bytes())
p = EvaluationProtocol.from_dict(cfg["protocol"])
prediction = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
reference = np.array([[0., 0., 0.], [1., .01, 0.]])
print(json.dumps([fast.surface_metrics(prediction, reference, t, p.nn_chunk_size).to_dict()
                  for t in (p.oa_threshold_m, p.sg_threshold_m)]))
"""],
        cwd=WORKERS,
        check=True,
        stdout=subprocess.PIPE,
    )
    # The second match is exactly at the strict OA cutoff and inside SG.
    oa, sg = json.loads(result.stdout)
    assert oa == pytest.approx({"precision": 1 / 3, "recall": 1 / 2, "fscore": 0.4})
    assert sg == pytest.approx({"precision": 2 / 3, "recall": 1, "fscore": 0.8})


@pytest.mark.skipif(shutil.which("g++") is None, reason="The renderer requires g++")
def test_saved_predictions_reach_the_evaluator_without_a_model(tmp_path: Path) -> None:
    # Build in a private copy. No previous draw.so or importable model checkout.
    shutil.copytree(
        ROOT / "multi_object",
        tmp_path / "multi_object",
        symlinks=True,
        ignore=shutil.ignore_patterns("*.so", "draw.sha256", "__pycache__"),
    )
    shutil.copytree(ROOT / "benchmark", tmp_path / "benchmark")
    subprocess.run(
        [sys.executable, "-B", "multi_object/build_renderer.py"],
        cwd=tmp_path,
        check=True,
    )
    shape = tmp_path / "multi_object/workers/goal46_20261216/shape"
    renderer = shape / "draw.so"
    assert (
        hashlib.sha256(renderer.read_bytes()).hexdigest()
        == (shape / "draw.sha256").read_text().strip()
    )
    assert ctypes.CDLL(str(renderer)).draw

    # The real evaluator verifies the renderer, wheel, geometry kernels and
    # protocol before it asks for the first prediction. Stop at this boundary.
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "benchmark/evaluate.py",
            "empty",
            "--sensor",
            "sensor",
            "--resources",
            "resources",
            "--check-only",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "Missing or empty: predictions/fixed_R.json" in result.stderr


def test_visibility_with_occlusion_and_unknown_depth() -> None:
    support = runpy.run_path(
        str(WORKERS / "goal49_20261216/visibility/zbuffer_visibility.py")
    )["zbuffer_support"]
    # Samples cover self-occlusion, another object, unknown depth, a second
    # camera recovering visibility, and a point outside both images.
    inside = np.array([[1, 1, 1, 1, 0], [0, 0, 0, 1, 0]], dtype=bool)
    samples = np.ones(inside.shape)
    mesh = samples.copy()
    mesh[0, 0] = 0.9
    other = np.array([[0, 0.9, np.nan, 0.9, 0], [0, 0, 0, 0, 0]])
    self_visible, scene_visible = support(inside, samples, mesh, other)
    np.testing.assert_array_equal(self_visible, [False, True, True, True, False])
    np.testing.assert_array_equal(scene_visible, [False, False, True, True, False])
