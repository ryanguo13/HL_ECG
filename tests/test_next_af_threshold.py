"""AF threshold diagnostics use no private data in release tests."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.next_hl import af_threshold as audit
from scripts.next_hl.order_ledger import _read


def test_two_endpoint_crossing_and_stable_ties():
    truth = np.array([True, True, False, False])
    scores = np.array([[.1, .4, .1, .6], [.1, .7, .05, .4]])
    row = audit._account(truth, scores, np.array([.5, .5]))
    assert row["fixed"][1][2] == 1
    assert row["fixed"][0][0] == .5
    assert row["corners"]["new"] == dict(fn=1, fp=0)
    totals = audit.summarize([row])
    assert totals["crossing"]["net"] == [1]
    assert totals["all"]["mean_contribution"] == .375
    bins = audit._low(truth, scores, scores)
    assert bins[2]["negative"] == .5 and bins[2]["positive"] == 0
    assert sum(b["n"] for b in bins) == 1


def test_cut_change_alone_never_changes_ranks():
    truth = np.array([True, False])
    scores = np.array([[.5, .6], [.5, .6]])
    row = audit._account(truth, scores, np.array([.5, .4]))
    assert row["positive"]["01"]["n"] == 1
    assert row["corners"]["mean_cut_effect"]["fn"] == -1
    assert row["shared"][1][3] == 1
    assert audit.summarize([row])["all"]["net"] == [0]
    with pytest.raises(ValueError):
        audit._account(~np.zeros(2, dtype=bool), scores, np.array([.5, .4]))


@pytest.mark.parametrize("group", audit.GROUPS)
def test_published_thresholds(group):
    data = _read("af_threshold")
    assert data["states"] == list(audit.STATES) and data["upper_inclusive"] == list(audit.UPPER)
    rows = data["groups"][group]
    source = _read("alignment_cases")["groups"][group]["folds"]
    assert len(rows) == 5
    for row, old in zip(rows, source, strict=True):
        audit._validate(row, old)
        for field in ("fn", "fp"):
            c = row["corners"]
            assert c["mean_score_effect"][field] + c["mean_cut_effect"][field] == (
                c["new"][field] - c["old"][field])
    assert audit.summarize(rows) == data["summary"][group]
    bad = deepcopy(rows[0])
    bad["low_by_positive"][0]["positive"] += 1
    with pytest.raises(ValueError, match="low-score"):
        audit._validate(bad, source[0])


def test_reported_cells_and_fold_zero():
    data = _read("af_threshold")
    for group, nets in (("HYP_no_STTC", [-669, -6, 0, 29, -646]),
                        ("STTC_MI", [313, 291, 0, 36, 640])):
        stats = data["summary"][group]
        assert [sum(stats[k]["net"]) for k in ("low", "high", "opposite", "crossing", "all")] == nets
    lowest = [r["low_by_positive"][0] for r in data["groups"]["HYP_no_STTC"]]
    assert [sum(v[k] for v in lowest) for k in ("n", "positive", "negative")] == [124, -480, 23]
    assert lowest[0]["positive"] + lowest[0]["negative"] == -453
