import numpy as np
import pytest

from scripts.next_hl import clock_history as h
from scripts.next_hl.order_ledger import _read


def test_repair_half_tie_and_reintroduce_an_error():
    x = np.tile([1., 0., 1., 2.], (len(h.MODELS), 1))
    x[3] = x[h.MODELS.index("AMbase")] = [1., 1., 0., 1.]
    p = np.arange(4) == 0
    r = h._audit(x, p, ~p)["arms"]
    assert r["AM"]["old_fixed"] == 1
    assert r["AM"]["old_added"] == .5
    assert r["AM"]["recovered"] == .5
    assert r["AM"]["lost"] == 1
    assert r["AMbase"]["recovered"] == r["AMbase"]["lost"] == 0
    x[-1, 0] = 0
    with pytest.raises(ValueError):
        h._audit(x, p, ~p)


def test_public_history():
    data = _read("clock_history")
    h.check_public(data, _read("clock_cases"))
    for p in data["folds"]:
        for r in p.values():
            assert len({a["shared"]+a["fixed"] for a in r["arms"].values()}) == 1
            assert len({(a["old_fixed"], a["old_added"]) for a in r["arms"].values()}) == 1
