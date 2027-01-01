"""Synthetic checks for the M fold-local basis and its deployment map."""

from pathlib import Path

import numpy as np
import pytest

from harness.audit_rules import audit_source, runtime_guard
from harness.evaluate_policy import _compile, _modules
from policies.candidates.T.builder import sources
from scripts.next_hl import morphology_basis as mb


def _design(n=29):
    x = np.random.default_rng(42).normal(size=(n, 1895))
    x[:, mb.PARENT] *= np.linspace(.1, 2., 272)
    x[:, mb.ODD] = np.tanh(x[:, mb.PARENT])
    x[:, 1623:] = x[:, mb.ODD] ** 2
    return x


def test_mapping_matches_deployed_t_without_fitting_dictionary():
    audit_source(Path(mb.__file__).read_bytes(), "training.py")
    with _modules(_compile("inference.py", sources()[0])) as module:
        names = module.inference.FEATURE_NAMES
        np.testing.assert_array_equal(module.inference._T_COLUMNS, mb.PARENT)
    assert len(names) == 1895
    assert len(mb.PARENT) == len(mb.ODD) == 272
    for j, (p, o) in enumerate(zip(mb.PARENT, mb.ODD, strict=True)):
        assert names[p].startswith("f3.") and not names[p].endswith("missing")
        assert names[o] == "t.odd." + names[p]
        assert names[1623 + j] == "t.even." + names[p]


def test_correlations_rank_only_training_rows_and_are_repeatable():
    x = _design()
    x.flags.writeable = False
    with runtime_guard():
        first = mb.fit_basis(x, "M")
        second = mb.fit_basis(x, "M")
        first.transform(np.zeros((3, 1895)))
    expected = np.array([np.corrcoef(x[:, p], x[:, o])[0, 1]
                         for p, o in zip(mb.PARENT, mb.ODD, strict=True)])
    np.testing.assert_allclose(first.rho, expected, rtol=0., atol=2e-15)
    top = np.sort(np.argsort(-expected)[:136])
    for name in ("M", "Mshift", "Mdrop"):
        np.testing.assert_array_equal(mb.fit_basis(x, name).selected, top)
    low = mb.fit_basis(x, "Mlow")
    np.testing.assert_array_equal(low.selected, np.setdiff1d(np.arange(272), top))
    np.testing.assert_array_equal(first.rho, second.rho)
    np.testing.assert_array_equal(first.selected, second.selected)


def test_constant_decimal_and_exact_ties_use_original_index():
    x = np.zeros((21, 1895))
    x[:, mb.PARENT] = .1
    x[:, mb.PARENT[1::2]] = np.linspace(-1., 2., len(x))[:, None]
    x[:, mb.ODD] = np.tanh(x[:, mb.PARENT])
    x[:, 1623:] = x[:, mb.ODD] ** 2
    m = mb.fit_basis(x, "M")
    np.testing.assert_array_equal(m.rho[::2], 0.)
    np.testing.assert_array_equal(m.rho[1::2], m.rho[1])
    np.testing.assert_array_equal(m.selected, np.arange(1, 272, 2))
    for rows in (x[:1], np.zeros_like(x)):
        high, low = (mb.fit_basis(rows, k) for k in ("M", "Mlow"))
        np.testing.assert_array_equal(high.rho, 0.)
        np.testing.assert_array_equal(high.selected, np.arange(136))
        np.testing.assert_array_equal(low.selected, np.arange(136, 272))


@pytest.mark.parametrize("name", mb.NAMES)
def test_column_order_shift_and_width_on_unrelated_probes(name):
    m = mb.fit_basis(_design(), name)
    n = {"Mopen": 0, "Mpruned": 272}.get(name, 136)
    assert m.width == 1895 - n and m.selected.shape == (n,)
    x = np.arange(3 * 1895, dtype=float).reshape(3, 1895)
    x.flags.writeable = False
    expected = np.delete(x, mb.ODD[m.selected], axis=1)
    if name != "Mdrop":
        for i, j in enumerate(m.selected):
            other = m.selected[(i + 68) % 136] if name == "Mshift" else j
            if name == "Mshift":
                assert other != j
            p = mb.PARENT[j]
            expected[:, p] = (x[:, p] + x[:, mb.ODD[other]]) / np.sqrt(2.)
    np.testing.assert_array_equal(m.transform(x), expected)
    assert m.transform(x[:0]).shape == (0, m.width)


@pytest.mark.parametrize("name", mb.NAMES)
def test_expansion_preserves_scores_penalty_and_all_unit_columns(name):
    m = mb.fit_basis(_design(), name)
    # Disjoint supports and unit column norms imply A.T @ A == I.
    a = m.expand(np.eye(m.width))
    assert np.count_nonzero(a, axis=1).max() == 1
    np.testing.assert_allclose(np.linalg.norm(a, axis=0), 1., rtol=0, atol=3e-16)
    rng = np.random.default_rng(31)
    w = rng.normal(size=(m.width, 5))
    x = rng.normal(size=(7, 1895))
    full = m.expand(w)
    np.testing.assert_allclose(m.reduce(full), w, rtol=5e-16, atol=0.)
    np.testing.assert_allclose(m.transform(x) @ w, x @ full, rtol=0., atol=5e-12)
    np.testing.assert_allclose(np.sum(full**2, axis=0), np.sum(w**2, axis=0), rtol=5e-15)
    if name == "Mdrop":
        np.testing.assert_array_equal(full[mb.ODD[m.selected]], 0.)
    elif name == "Mopen":
        np.testing.assert_array_equal(full, w)


@pytest.mark.parametrize("column", [mb.PARENT[0], mb.ODD[136], 1894])
def test_training_map_drift_is_rejected(column):
    x = _design()
    x[-1, column] += .1
    with pytest.raises(ValueError, match="mapping"):
        mb.fit_basis(x, "Mopen")


def test_invalid_inputs():
    x = _design()
    m = mb.fit_basis(x, "M")
    with pytest.raises(ValueError, match="Unregistered"):
        mb.fit_basis(x, "M2")
    with pytest.raises(ValueError, match="Empty"):
        mb.fit_basis(x[:0], "M")
    for bad in (x[0], x[:, :-1], x.astype(complex), np.full_like(x, np.inf)):
        with pytest.raises(ValueError):
            mb.fit_basis(bad, "M")
        with pytest.raises(ValueError):
            m.transform(bad)
        with pytest.raises(ValueError):
            m.reduce(bad.T)
    for bad in (np.zeros((1895, 2)), np.full((m.width, 2), np.nan)):
        with pytest.raises(ValueError):
            m.expand(bad)
