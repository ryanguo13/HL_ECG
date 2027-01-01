import numpy as np
import pytest

from scripts.next_hl.k_source import _changes, paired


def test_source_correlations_and_opposition():
    x = np.array([[-1., 1., 0.], [0., 1., 1.], [1., 1., 0.]])
    change = np.array([[1., 2., 0.], [-1., 2., 1.]])
    r = paired(x, np.tanh(x), change)
    assert r["varying"] == r["rho_at_least_095"] == 2
    assert r["median_rho"] == pytest.approx(1.)
    assert r["opposite"] == 1
    with pytest.raises(ValueError, match="pairing"):
        paired(x, np.roll(np.tanh(x), 1, axis=1), change)


def test_no_positive_and_cross_check_all_scores():
    terms = np.ones((2, 6))
    selected = np.zeros(2, dtype=bool)
    assert _changes(terms, np.full(2, 6.), selected)["n"] == 0
    with pytest.raises(ValueError, match="decomposition"):
        _changes(terms, np.array([6., 4.]), selected)
