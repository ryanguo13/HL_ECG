import numpy as np
import pytest

from scripts.next_hl import ar_level as a
from scripts.next_hl.order_ledger import _read


def test_straight_bridge_and_reference():
    bridge = np.broadcast_to(np.arange(12)[None, :, None], (5, 12, 6)).astype(float)
    ref = np.ones((5, 6))
    d = a._measure(bridge, ref, ref, np.arange(39, 44), np.full(5, 51), -ref,
                   np.zeros(5), 0.)
    assert d["gap"] == 5.5 and d["local"] == 4.5 and d["delta"] == 11.
    assert d["chord"] < 1e-12 and d["width_ms"] == 102 and d["overlap"] == .4
    assert d["gap_cos"] == pytest.approx(1.)
    assert a._agreement(ref * np.array([1,-1,1,-1,1])[:, None]) == pytest.approx(-1.)


@pytest.mark.parametrize("key,n", [("five", [224, 97, 864, 1019]), ("ten", [124, 56, 414, 604])])
def test_matching(key, n):
    s = _read("ar_level")[key]
    assert [s[g]["n"] for g in ("H01","H11","H","S")] == n
    assert sum(s[g]["n"] for g in ("H00","H01","H10","H11")) == n[2]
    for d in s.values():
        for k, v in d.items():
            if k == "n":
                continue
            assert sum(v["closer"]) <= d["n"] and len(v["median"]) == 3
            if k.endswith("cos"):
                assert max(map(abs, v["median"])) <= 1 + 1e-12
    if key == "five":
        assert [s[g]["gap"]["closer"] for g in ("H01","H11")] == [[121,103],[56,41]]
        assert [round(s[g]["gap_cos"]["median"][0], 4) for g in ("H01","H11")] == [.9848,.9911]
