"""Synthetic, exhaustive cross-checks for the rank-loss decomposition."""

from itertools import product

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.t_rank_audit import _stable, audit_class, counts


def test_inversion_count_and_tie_credit():
    assert counts([1, 2, 2], [2, 2, 3, 0]) == (3, 4, 5, 4)


@pytest.mark.parametrize("c", range(5))
def test_partition_agrees_with_brute_force_and_auc(c):
    # Include all label combinations except the filtered all-negative record.
    y = np.array(list(product((0, 1), repeat=5))[1:] * 3)
    scores = (np.arange(len(y)) ** 2 + 13 * np.arange(len(y))) % 17
    report, exact = audit_class(y, scores, c)
    pos = y[:, c] == 1
    diff = scores[pos, None] - scores[None, ~pos]
    for view in (report["strata"], report["tails"], exact):
        assert sum(a["pairs"] for a in view.values()) == diff.size
        assert sum(a["inversions"] for a in view.values()) == (diff < 0).sum()
        assert sum(a["ties"] for a in view.values()) == (diff == 0).sum()
        assert sum(a["loss_share"] for a in view.values()) == pytest.approx(1)
        assert sum(a["auc_loss"] for a in view.values()) == pytest.approx(1 - roc_auc_score(pos, scores))
        assert all(a["pairs"] == a["p"] * a["n"] for a in view.values())
    # NORM mixed with a disease may not silently become an isolated positive.
    if c:
        assert report["strata"]["with_NORM vs no_NORM"]["p"] == 8 * 3
        assert report["strata"]["comorbid vs no_NORM"]["p"] == 7 * 3
    else:
        assert report["strata"]["only vs one"]["pairs"] == 3 * (4 * 3)


def test_tied_tail_boundaries_and_perfect_ranking():
    y = np.tile(np.eye(5, dtype=int), (11, 1))
    tied, _ = audit_class(y, np.zeros(len(y)), 0)
    assert tied["tails"] == {"low vs high": tied["total"]}
    assert tied["total"]["rate"] == 0.5
    perfect, _ = audit_class(y, y[:, 0], 0)
    assert perfect["total"]["auc_loss"] == 0
    assert perfect["total"]["loss_share"] is None
    with pytest.raises(ValueError, match="both classes"):
        audit_class(y[y[:, 0] == 0], np.zeros(44), 0)


def test_stable_patterns_require_support_and_excess_error_in_both_splits():
    def cell(share, p=30, rate=0.2):
        return dict(p=p, n=25, rate=rate, loss_share=share)

    exact = {"fit": {"a": cell(.5), "b": cell(.2), "c": cell(.3), "d": cell(.2)},
             "dev": {"a": cell(.1), "b": cell(.3), "c": cell(.5, p=19), "d": cell(.2, rate=.1)}}
    result = _stable(exact, {s: {"rate": .1} for s in exact})
    assert list(result) == ["b", "a"]
