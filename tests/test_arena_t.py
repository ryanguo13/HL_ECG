import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from policies.candidates.Y.builder import sources as parent_sources
from policies.candidates.T.builder import sources


def _load(sources_pair):
    return evaluator._modules(*[evaluator._compile(k, v) for k, v in
                                zip(("inference.py", "training.py"), sources_pair)])


@pytest.mark.parametrize("prune", [False, True])
def test_parent_prefix_and_bounded_terms(prune):
    t = np.arange(5000) % 420 - 170
    z = np.exp(-.5 * (t/6)**2) - .3 * np.exp(-.5 * ((t-125)/18)**2)
    strip = np.linspace(-1., 1.5, 12)[:, None] * z
    x = np.stack([strip, -strip, 2*strip, np.zeros_like(strip)]).astype(np.float32)
    x.flags.writeable = False
    parent = parent_sources()
    child = sources(prune)
    assert parent[1] == child[1]
    with threadpool_limits(1), _load(parent) as mod:
        params = mod.training.fit(x, np.eye(5)[:4])
        original = mod.inference.features_batch(x, params)
        names = mod.inference.FEATURE_NAMES
    indices = [i for i, key in enumerate(names) if key.startswith("f3.") and "missing" not in key]
    assert len(names) == 1351 and len(indices) == 272
    with threadpool_limits(1), _load(child) as mod:
        new = mod.inference.FEATURE_NAMES
        observed = mod.inference.features_batch(x, params)
        assert new[:len(names)] == names and len(new) == len(set(new))
        assert new[len(names):] == tuple(f"t.{prefix}." + names[i] for prefix in
                                         (("odd",) if prune else ("odd", "even")) for i in indices)
        np.testing.assert_array_equal(original, observed[:, :len(names)])
        odd = np.tanh(original[:, indices])
        expected = odd if prune else np.column_stack((odd, odd**2))
        np.testing.assert_array_equal(observed[:, len(names):], expected)
        assert np.max(np.abs(odd)) <= 1 and np.min(odd) < 0
        np.testing.assert_array_equal(odd[-1], np.zeros_like(odd[-1]))
        params["coef"] = np.ones((len(new), 5))
        model = mod.inference.Predictor(params)
        np.testing.assert_array_equal(model.observe(x[0])[0], observed[0])
