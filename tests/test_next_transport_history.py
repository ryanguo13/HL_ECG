import numpy as np
import pytest

from scripts.next_hl import transport_history as h
from scripts.next_hl.order_ledger import _read


def test_repair_half_tie_and_reintroduce_an_error():
    x = np.tile([1., 0., 1., 2.], (len(h.MODELS), 1))
    x[3] = x[h.MODELS.index("ANbase")] = [1., 1., 0., 1.]
    p = np.arange(4) == 0
    r = h._audit(x, p, ~p)["arms"]
    assert r["AN"]["old_fixed"] == 1
    assert r["AN"]["old_added"] == .5
    assert r["AN"]["recovered"] == .5
    assert r["AN"]["lost"] == 1
    assert r["ANbase"]["recovered"] == r["ANbase"]["lost"] == 0
    x[-1, 0] = 0
    with pytest.raises(ValueError):
        h._audit(x, p, ~p)


@pytest.mark.parametrize("kind", ("integer", "overlap", "empty", "nonfinite"))
def test_history_requires_two_disjoint_boolean_pools_and_finite_scores(kind):
    scores = np.zeros((len(h.MODELS), 4))
    pos = np.arange(4) == 0
    neg = ~pos
    if kind == "integer":
        pos = pos.astype(int)
    elif kind == "overlap":
        neg[0] = True
    elif kind == "empty":
        pos[:] = False
    else:
        scores[0, 2] = np.nan
    with pytest.raises(ValueError, match="history pool"):
        h._audit(scores, pos, neg)


def test_history_requires_both_pools_on_each_fold():
    with pytest.raises(ValueError, match="Incomplete"):
        h.check_public(dict(folds=[dict(norm={}) for _ in h.FOLDS]), {})


def test_public_history():
    data = _read("transport_history")
    h.check_public(data, _read("transport_cases"))
    for p in data["folds"]:
        for r in p.values():
            assert len({a["shared"]+a["fixed"] for a in r["arms"].values()}) == 1
            assert len({(a["old_fixed"], a["old_added"]) for a in r["arms"].values()}) == 1
