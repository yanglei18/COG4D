"""Check batching and pair isolation with a deterministic CPU stand-in."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from cog4d.adapters import mast3r


class Tensor(np.ndarray):
    def unsqueeze(self, axis):
        return np.expand_dims(self, axis)

    def detach(self):
        return self


def pair(value, width=30):
    return tuple(
        np.full((18, w, 3), v, np.uint8) for w, v in [(width, value), (19, value + 10)]
    )


@pytest.fixture
def backend(monkeypatch):
    calls = []
    monkeypatch.setattr(
        mast3r, "import_module", lambda _: SimpleNamespace(inference_mode=nullcontext)
    )

    def norm(image):
        return np.asarray(image).transpose(2, 0, 1).view(Tensor)

    def infer(views, model, device, batch_size, verbose):
        assert batch_size == len(views)
        assert len({v["instance"] for p in views for v in p}) == 2 * batch_size
        calls.append(batch_size)
        if model is not None and batch_size > model:
            raise RuntimeError("CUDA out of memory")
        output = {}
        for i, key in enumerate(("conf", "desc_conf")):
            desc = np.concatenate([p[i]["img"] for p in views]).transpose(0, 2, 3, 1)
            output[f"pred{i + 1}"] = {
                "desc": desc.view(Tensor),
                key: np.asarray(desc[..., 0]),
            }
        return output

    def nearest(render, obs, **kwargs):
        assert render.shape == obs.shape
        assert kwargs == dict(device="cpu", subsample_or_initxy1=1, block_size=32)
        return np.array([[render[0, 0, 0], 0]]), np.array([[obs[0, 0, 0], 0]])

    return mast3r.Matcher(None, infer, nearest, norm, "cpu"), calls


def test_grouping_and_order(backend):
    matcher, calls = backend
    pairs = [pair(1), pair(2, 48), pair(3, 33), pair(4), pair(5, 47)]
    results = mast3r._run_mast3r_batch(pairs, matcher, batch_size=2, nn_block_size=32)
    assert calls == [2, 1, 2]
    for i, (inputs, result) in enumerate(zip(pairs, results, strict=True), 1):
        single = mast3r._run_mast3r_matches(*inputs, matcher, nn_block_size=32)
        for actual, expected in zip(result, single, strict=True):
            np.testing.assert_array_equal(actual, expected)
        obs, render, size, scores = result
        np.testing.assert_array_equal(obs, [[i, 0]])
        np.testing.assert_array_equal(render, [[i + 10, 0]])
        np.testing.assert_array_equal(scores, [i])
        assert size == ((48 if i in (2, 5) else 32), 16)


def test_oom_backoff(backend):
    matcher, calls = backend
    matcher.model = 2
    results = mast3r._run_mast3r_batch(
        [pair(i) for i in range(6)], matcher, batch_size=4, nn_block_size=32
    )
    assert calls == [4, 2, 2, 2]
    assert [r[-1][0] for r in results] == list(range(6))
    calls.clear()
    matcher.model = 0
    with pytest.raises(RuntimeError, match="out of memory"):
        mast3r._run_mast3r_batch([pair(1)] * 4, matcher, batch_size=4)
    assert calls == [4, 2, 1]


def test_invalid_and_empty(backend):
    matcher, calls = backend
    assert mast3r._run_mast3r_batch([], matcher, batch_size=1) == []
    with pytest.raises(ValueError, match="batch_size"):
        mast3r._run_mast3r_batch([], matcher, batch_size=0)
    assert not calls
