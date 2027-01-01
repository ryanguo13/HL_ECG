import numpy as np
import pytest

from scripts.t_context_audit import strata


def test_conditional_ranks_ties_threshold_and_empty_groups():
    y = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0],
                  [0, 0, 1, 0, 0], [0, 1, 0, 0, 0]])
    p = np.full(y.shape, .5)
    p[:, 0] = [.1, .5, .9, .5]
    report = strata(y, p)
    target = report["NORM"]
    assert target["MI"]["present"]["auroc"] == .5
    assert target["MI"]["absent"]["auroc"] == 0.
    assert target["CD"]["present"]["auroc"] is None
    assert report["HYP"]["all"]["auroc"] is None
    assert target["all"]["fixed_05"] == {"fn": 2, "fp": 1}
    assert target["all"]["positive_le_01"] == target["all"]["negative_ge_09"] == 1
    for other, groups in target.items():
        if other != "all":
            for k in ("n_pos", "n_neg", "positive_le_01", "negative_ge_09"):
                assert sum(row[k] for row in groups.values()) == target["all"][k]
    with pytest.raises(ValueError):
        strata(y, p[:, :4])
    p[0, 0] = np.nan
    with pytest.raises(ValueError):
        strata(y, p)
