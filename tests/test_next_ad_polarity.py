"""Public reconstruction and synthetic ties for the fixed-penalty comparison."""

import numpy as np
import pytest

from scripts.next_hl.ad_polarity import MODELS, paired, summary
from scripts.next_hl.order_ledger import _read


def test_half_pairs_share_tie_threshold():
    scores = np.array([[1, 1], [2, 1], [1, 2], [1, 1], [2, 1]])
    t = np.array([True, False])
    r = paired(t, scores)
    assert r["half_pairs"] == {"00100": 1, "10110": 1}
    assert summary([r])["Iamp100_to_K"]["net"] == [.5]
    with pytest.raises(ValueError, match="Empty"):
        paired(t & False, scores)


def test_registered_aggregate_and_five_folds():
    result = _read("ad_polarity")
    assert result["models"] == list(MODELS)
    assert [r["outer"] for r in result["controls"]] == list(range(5))
    for r in result["controls"]:
        assert r["amplitude_ridge"] < 1e-7
        assert max(r["matched"], r["amplitude_scores"]) < 2e-10
    cases = _read("conditional_cases")["groups"]
    for group, rows in result["groups"].items():
        assert len(rows) == 5
        assert result["effects"][group] == summary(rows)
        for i, row in enumerate(rows):
            hist = row["half_pairs"]
            assert all(len(key) == 5 and set(key) <= {"0", "1"} for key in hist)
            assert sum(hist.values()) == 2*row["positive"]*row["negative"]
            if group in cases:
                ref = cases[group]["folds"][i]
                for name in ("K", "AC"):
                    loss = sum(n for bits, n in hist.items() if bits[MODELS.index(name)] == "1") / 2
                    assert loss == ref["arms"][name]["loss"]
    assert result["effects"]["STTC_MI"]["Iamp100_to_K"]["net"] == [-130, 110, 87, 248, 82]


def test_equal_fold_average_with_unequal_denominators():
    a = dict(positive=1, negative=5, half_pairs={"00100": 4, "00000": 6})
    b = dict(positive=1, negative=1, half_pairs={"00010": 2})
    assert summary([a, b])["Iamp100_to_K"] == dict(net=[2, -1], mean_gain=-.3)
