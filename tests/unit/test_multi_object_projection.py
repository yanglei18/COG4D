"""Differential tests against the untouched correspondence-stage functions."""

from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
from zipimport import zipimporter

import numpy as np
import pytest

from cog4d.correspondence import rendering
from cog4d.full_config import RenderingConfig
from cog4d.pipeline import correspondence_stage as stage
from cog4d.runtime.g49_projection import accelerated_projection, accelerated_rendering


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
@pytest.mark.parametrize("limit", [0, 31, 30_000])
def test_projection_and_mutation(dtype, limit):
    rng = np.random.default_rng(42)
    points = rng.normal(size=(22, 37, 3)).astype(dtype)[:, ::-1]
    confidence = rng.random((22, 37)).astype(dtype)
    points[0, :3] = np.diag([np.nan, np.inf, -np.inf])
    confidence[1, :4] = [np.nan, np.inf, -np.inf, 0.5]
    scene = SimpleNamespace(world_points=points, confidence=confidence)
    expected = stage._scene_support_mask(scene, min_confidence=0.5)
    validity = expected.copy(order="F")
    validity[0, :3] = True
    reference = validity.copy()
    projection = stage.estimate_projection_dlt(points, reference, max_points=limit)
    original = stage.estimate_projection_dlt
    with accelerated_projection(stage):
        assert stage.estimate_projection_dlt is not original
        mask = stage._scene_support_mask(scene, min_confidence=0.5)
        actual = stage.estimate_projection_dlt(points, validity, max_points=limit)
    np.testing.assert_array_equal(mask, expected, strict=True)
    np.testing.assert_array_equal(validity, reference, strict=True)
    assert actual.dtype == projection.dtype
    assert actual.tobytes() == projection.tobytes()
    assert stage.estimate_projection_dlt is original


@pytest.mark.parametrize("shape", [(2, 3, 3), (2, 3, 2), (3, 3, 3)])
def test_error_and_restore(shape):
    original = stage.estimate_projection_dlt
    support = stage._scene_support_mask
    points = np.ones(shape, dtype=np.float32)
    points[0, 0, 0] = np.nan
    validity = np.ones((2, 3), dtype=bool)
    reference = validity.copy()
    with pytest.raises(ValueError) as expected:
        original(points, reference)
    with pytest.raises(ValueError) as actual:
        with accelerated_projection(stage):
            stage.estimate_projection_dlt(points, validity)
    assert actual.value.args == expected.value.args
    np.testing.assert_array_equal(validity, reference)
    assert stage.estimate_projection_dlt is original
    assert stage._scene_support_mask is support


@pytest.mark.parametrize("name", ["estimate_projection_dlt", "_scene_support_mask"])
def test_unknown_source_keeps_both_functions(name):
    other = SimpleNamespace(
        estimate_projection_dlt=stage.estimate_projection_dlt,
        _scene_support_mask=stage._scene_support_mask,
    )
    setattr(other, name, lambda: None)
    original = vars(other).copy()
    with accelerated_projection(other):
        assert vars(other) == original


@pytest.mark.parametrize("source", ["original", "modified", "missing"])
def test_renderer_wheel_source_guard(tmp_path, source):
    wheel = tmp_path / "runtime.whl"
    member = "cog4d/correspondence/rendering.py"
    with ZipFile(wheel, "w") as archive:
        if source != "missing":
            data = Path(rendering.__file__).read_bytes()
            archive.writestr(member, data if source == "original" else data + b"\n")
    module = SimpleNamespace(
        __loader__=zipimporter(str(wheel)),
        __file__=str(wheel / member),
        _render_points=rendering._render_points,
        CandidateRenderer=SimpleNamespace(_render_candidate=lambda: None),
    )
    original = vars(module).copy()
    candidate = module.CandidateRenderer._render_candidate
    with accelerated_rendering(module):
        assert (module._render_points is not rendering._render_points) == (
            source == "original"
        )
        assert (module.CandidateRenderer._render_candidate is not candidate) == (
            source == "original"
        )
    assert vars(module) == original
    assert module.CandidateRenderer._render_candidate is candidate


def test_renderer_without_source():
    with accelerated_rendering(SimpleNamespace()):
        pass


@pytest.mark.parametrize("chunk", [1, 13, 131_072])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("box", [None, (2, 3, 17, 12), (3, 3, 4, 4)])
def test_radius_one_exact_pixels(chunk, sign, box):
    rng = np.random.default_rng(77)
    points = rng.integers(-3, 26, (300, 3)).astype(float)
    points[:, 2] = rng.choice([1, 2, 3], len(points))
    points[:, :2] *= points[:, 2:]
    # Center and neighboring ties, half-pixel boundaries, halo, invalid depths.
    points[:10] = [
        [3.5, 3.5, 1],
        [4, 4, 1],
        [3, 4, 1],
        [17, 12, 1],
        [1, 2, 1],
        [np.nan, 2, 1],
        [0, 0, 0],
        [0, 0, 1e-8],
        [0, 0, -1],
        [2.5, 3, 1],
    ]
    colors = rng.integers(0, 256, points.shape, dtype=np.uint8)
    projection = sign * np.eye(3, 4)
    original = rendering._render_points
    kwargs = dict(width=21, height=15, splat_radius=1, chunk_size=chunk, crop_box=box)
    expected = original(points, colors, projection, **kwargs)
    with accelerated_rendering(rendering):
        assert rendering._render_points is not original
        actual = rendering._render_points(points, colors, projection, **kwargs)
    assert rendering._render_points is original
    for result, baseline in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, baseline, strict=True)


def test_threaded_candidate_renders_share_readonly_mesh():
    rng = np.random.default_rng(12)
    points = rng.random((500, 3)) + 1
    renderer = rendering.CandidateRenderer(
        points,
        rng.integers(0, 256, points.shape, dtype=np.uint8),
        RenderingConfig(min_visible_points=1, candidate_render_workers=2),
    )
    kwargs = dict(
        scene_partial=points,
        source_mask=np.ones((32, 32), bool),
        projection=np.diag([16, 16, 1]) @ np.eye(3, 4),
    )
    expected = renderer.render(**kwargs)
    with accelerated_rendering(rendering):
        actual = renderer.render(**kwargs)
    for result, baseline in zip(actual, expected, strict=True):
        assert result.canonical_points is renderer.canonical_points
        assert not result.canonical_points.flags.writeable
        for key in ("canonical_points", "validity", "point_index", "image"):
            np.testing.assert_array_equal(
                getattr(result, key), getattr(baseline, key), strict=True
            )
