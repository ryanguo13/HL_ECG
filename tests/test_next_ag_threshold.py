"""Reconcile grouped-fit AG threshold and shared-endpoint ledgers."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.next_hl import ag_threshold as audit
from scripts.next_hl.order_ledger import _read


@pytest.mark.parametrize("sign", [1, -1])
def test_roles_swap_signs_and_keep_half_ties(sign):
    x = np.zeros((len(audit.ARMS), 2))
    y = np.zeros((len(audit.ARMS), 1))
    x[1, 1] = 1
    x[2] = 1, -1
    x[3] = -2, 0
    y[3] = -1
    involved, net, changes = audit._role(sign*x, sign*y, sign)
    # At endpoint 1 the AF flip is confined to the half where AE and AC agree.
    assert involved.tolist() == [True, True]
    assert net.tolist() == [.5, -.5]
    assert changes["AG"].tolist() == [[0, .5, -.5, -.75], [.5, 0, .5, 0]]


@pytest.mark.parametrize("group", audit.GROUPS)
def test_count_and_cut_conservation(group):
    data = _read("ag_threshold")
    rows = data["groups"][group]
    refs = _read("transfer_cases")["groups"][group]["folds"]
    assert len(rows) == 5
    for row, ref in zip(rows, refs, strict=True):
        audit.validate(row, ref)
    assert audit.threshold.summarize(rows) == data["summary"][group]
    bad = deepcopy(rows[0])
    bad["corners"]["score_only"]["fp"] += 1
    with pytest.raises(ValueError, match="cut attribution"):
        audit.validate(bad, refs[0])


def test_released_cohort_intersections():
    data = _read("ag_threshold")
    refs = [_read(k + "_cases") for k in ("transfer", "alignment", "orientation")]
    assert list(audit.ARMS) == data["arms"]
    for i, row in enumerate(data["tracked"]):
        audit._check_hist(row, [dict(models=r["models"], patterns=r["tracked"]["patterns"][i])
                                for r in refs])
    for key, counts in (("new_fn", [12, 2, 2]), ("recovered_fn", [10, 1, 0])):
        assert [sum(n for row in data["tracked"] for bits, n in row[key].items()
                    if bits[2:4] == pattern) for pattern in ("11", "10", "01")] == counts


def test_released_role_partitions_and_report():
    data = _read("ag_threshold")
    for row in data["roles"]:
        for key, part in row.items():
            for arm, v in part["arms"].items():
                assert np.sum(v["signs"]) == part["n"]
                for target in ("hyp", "sttc"):
                    fixed, added, net, _ = v[target]
                    assert net == fixed - added
                if key == "all":
                    for field in ("hyp", "sttc", "signs"):
                        np.testing.assert_array_equal(v[field], np.add(
                            row["cd"]["arms"][arm][field], row["no_cd"]["arms"][arm][field]))
    for key, expected in (("all", [246, 1031, -24]), ("cd", [100, 546, -25]),
                          ("af_both", [80, 294, -10]), ("af_hyp_down_sttc_up", [22, 15, -7])):
        assert np.sum([[r[key]["n"], *[r[key]["arms"]["AG"][k][2] for k in ("hyp", "sttc")]]
                       for r in data["roles"]], axis=0).tolist() == expected
    low = [b for r in data["groups"]["HYP"] for b in r["low_by_positive"][:2]]
    assert [sum(b[k] for b in low) for k in ("n", "positive", "negative")] == [382, 2274, 138]
