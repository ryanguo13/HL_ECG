from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from harness.audit_rules import audit_source, runtime_guard
from policies.candidates.next_e import heads
from scripts.next_hl import masked_ridge as ridge


def _sample():
    rng = np.random.default_rng(203)
    x = rng.normal(size=(73, 11)) + 1.3
    z = rng.normal(size=(73, 7)) * np.arange(1, 8) + 3
    y = rng.integers(0, 2, size=(73, 5))
    x[:, -1], z[:, -1] = 0.1, 17.7
    z[:, 1] = x[:, 0]  # Exact collinearity across blocks.
    y[:, 4] = 1
    return x, y, z


def _direct(x, y, z, mask, option, base, rel):
    """Uncentered augmented least squares in raw units, including intercept."""
    lam, mult = option
    features = np.column_stack((x, z))
    w = np.zeros((features.shape[1], y.shape[1]))
    b = np.zeros(y.shape[1])
    for j, truth in enumerate(y.T):
        keep = np.r_[np.ptp(x, axis=0) > 0, mask[:, j] & (np.ptp(z, axis=0) > 0)]
        design = np.column_stack((np.ones(len(x)), features[:, keep]))
        penalty = lam * np.r_[np.full(x.shape[1], base[j]), mult * rel[:, j] * (z.std(0) / .1)**2]
        aug = np.vstack((design, np.diag(np.sqrt(np.r_[0., penalty[keep]]))))
        solution = np.linalg.lstsq(aug, np.r_[truth, np.zeros(design.shape[1])], rcond=None)[0]
        b[j], w[keep, j] = solution[0], solution[1:]
    return w, b


def test_audited_multimask_path_matches_independent_augmented_least_squares():
    audit_source(Path(ridge.__file__).read_bytes(), "training.py")
    x, y, z = _sample()
    rng = np.random.default_rng(490)
    masks = {"a": rng.random((7, 5)) > .4, "b": np.ones((7, 5), dtype=bool)}
    masks["a"][:, 1] = False
    grid = [(10., 1.), (1., 10.), (10., 1.)]
    base = {"a": np.array([10., 1., .1, 1., 1.])}
    relative = {"a": np.ones((3, 7, 5)), "b": rng.uniform(.2, 4., size=(7, 5))}
    relative["a"][2, 2:5] *= 10.
    for a in (x, y, z, *masks.values(), *base.values(), *relative.values()):
        a.flags.writeable = False
    with runtime_guard():
        result = ridge.paths(x, y, z, masks, iter(grid), relative=relative, base_relative=base)
    assert result.keys() == masks.keys()
    for name, mask in masks.items():
        factors = base.get(name, np.ones(5))
        for i, (option, (w, b)) in enumerate(zip(grid, result[name], strict=True)):
            rel = np.broadcast_to(relative[name], (len(grid), 7, 5))[i]
            ref_w, ref_b = _direct(x, y, z, mask, option, factors, rel)
            np.testing.assert_allclose(w, ref_w, atol=2e-13, rtol=1e-11)
            np.testing.assert_allclose(b, ref_b, atol=2e-13, rtol=1e-11)
            assert not w[11:][~mask].any() and not w[[10, -1]].any()
            assert not w[:, 4].any() and b[4] == 1.
            assert ridge.check_solution(x, y, z, mask, option, w, b,
                                        relative=rel, base_relative=factors) < 1e-10
    assert not np.array_equal(result["a"][0][0], result["a"][2][0])


def test_open_and_closed_controls_recover_original_paths():
    x, y, z = _sample()
    mask = np.ones((7, 5), dtype=bool)
    lambdas, mult = (1., 10., 100.), (1., 10.)
    original = heads.paths(x, y, {"Z": z}, lambdas, mult)
    result = ridge.paths(x, y, z, {"Z": mask, "T": ~mask}, product(lambdas, mult))
    for i, ((w, b), (wt, bt)) in enumerate(zip(result["Z"], result["T"], strict=True)):
        expected, bias = original["Z"][i]
        np.testing.assert_allclose(w, expected, atol=1e-13)
        np.testing.assert_allclose(b, bias, atol=1e-13)
        expected, bias = original["T"][i // 2]
        assert not wt[11:].any()
        np.testing.assert_allclose(wt[:11], expected, atol=1e-13)
        np.testing.assert_allclose(bt, bias, atol=1e-13)


def test_actual_penalties_share_factors_across_masks_outputs_and_grid(monkeypatch):
    x, y, z = _sample()
    sizes = []
    original = ridge.cho_factor

    def counted(a, **kwargs):
        sizes.append(len(a))
        return original(a, **kwargs)

    monkeypatch.setattr(ridge, "cho_factor", counted)
    full = np.ones((7, 5), dtype=bool)
    subset = full.copy()
    subset[3:, 1:3] = False
    subset[:, 3:] = False
    relative = np.ones((7, 5))
    relative[~subset] = 3.  # Inactive penalties cannot create extra systems.
    ridge.paths(x, y, z, {"all": full, "part": subset, "copy": subset},
                [(1., 10.), (10., 1.), (1., 10.)], relative={"copy": relative},
                base_relative={"part": np.full(5, 10.), "copy": np.full(5, 10.)})
    # Three base penalties (1, 10, 100), with added penalty 10 throughout.
    assert Counter(sizes) == {11: 3, 6: 3, 3: 2}


def test_mask_is_enforced_during_fit_and_targets_are_separable():
    x, y, z = _sample()
    mask = np.ones((7, 5), dtype=bool)
    mask[2:, 2] = False
    relative = np.full((7, 5), 2.)
    option = (10., 10.)
    w, b = ridge.paths(x, y, z, {"a": mask}, [option], relative=relative)["a"][0]
    other = y.copy()
    other[:, :2] = 1 - other[:, :2]
    changed = z.copy()
    changed[:, 2:] = x[:, :5]
    w2, b2 = ridge.paths(x, other, changed, {"a": mask}, [option], relative=relative)["a"][0]
    np.testing.assert_allclose(w[:, 2], w2[:, 2], atol=1e-13)
    np.testing.assert_allclose(b[2], b2[2], atol=1e-13)
    assert ridge.check_solution(x, y, z, mask, option, w, b, relative=relative) < 1e-10
    assert ridge.check_solution(x, y, z, mask, option, w, b) > 1e-4
    assert ridge.check_solution(x, y, z, mask, option, w, b + .1, relative=relative) >= .099
    for row in (10, 13, 17):
        bad = w.copy()
        bad[row, 2] = 1e-30
        with pytest.raises(ValueError, match="forbidden or constant"):
            ridge.check_solution(x, y, z, mask, option, bad, b)


@pytest.mark.parametrize("q", [0, 4])
def test_degenerate_design_reduces_to_unpenalized_intercept(q):
    x, y, z = np.full((3, 5), .1), np.array([[1.], [0.], [1.]]), np.full((3, q), 1.1)
    mask = np.ones((q, 1), dtype=bool)
    w, b = ridge.paths(x, y, z, {"a": mask}, [(1., 1.)])["a"][0]
    np.testing.assert_array_equal(w, np.zeros((5 + q, 1)))
    np.testing.assert_array_equal(b, y.mean(0))
    assert ridge.check_solution(x, y, z, mask, (1., 1.), w, b) < 1e-15


@pytest.mark.parametrize("replace", [
    {"masks": {}}, {"masks": {"a": np.ones((7, 5))}},
    {"masks": {"a": np.ones((5, 7), bool)}}, {"grid": []}, {"grid": [(1., 0.)]},
    {"grid": [(np.inf, 1.)]}, {"grid": [(1., 2., 3.)]},
    {"relative": np.ones((2, 7, 5))}, {"relative": -np.ones((7, 5))},
    {"base_relative": {"b": np.ones(5)}}, {"base_relative": {"a": np.ones((1, 5))}},
    {"base_relative": {"a": np.full(5, np.nan)}}, {"x": np.full((73, 1), np.inf)},
    {"y": np.zeros((72, 5))}, {"z": np.zeros(73)},
])
def test_invalid_training_inputs_rejected(replace):
    x, y, z = _sample()
    args = dict(x=x, y=y, z=z, masks={"a": np.ones((7, 5), bool)}, grid=[(1., 1.)])
    with pytest.raises(ValueError):
        ridge.paths(**{**args, **replace})
