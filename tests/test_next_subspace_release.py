"""Public AA ledger, including the close but decisive predeclared comparator."""

import csv
from io import StringIO

import pytest

from scripts.next_hl import subspace_ledger as ledger


def test_rebuild_public_decision_and_ledger():
    text = ledger.build()
    assert (ledger.PUBLIC / "subspace_lineage.csv").read_bytes() == text.encode()
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == ledger.NAMES
    assert [r["gate"] for r in rows] == ["stop"] + ["not_eligible"] * 7
    assert [int(r["mi_Z_rank_limit"]) for r in rows] == [24, 24, 24, 408, 0, 12, 24, 0]
    data = ledger._read("grouped_subspace")
    result = data["decisions"]["AA"]
    assert not result["pass_fit"] and result["hyp_negative_improved"]
    assert {k for k, value in result["checks"].items() if not value} == {
        "macro_AAperm", "mi_AAperm", "fixed_mi_AAperm"}
    assert set(r["lambda_multiplier_by_fold"] for r in rows) == {"|".join(["10x10"]*5)}
    assert rows[0]["folds_up_vs_P"] == "5"
    assert rows[0]["fit_group_macro_auroc"] == "0.9349799862"


@pytest.mark.parametrize("change", ["gap", "support", "ridge", "matched", "held", "maximum"])
def test_reject_incomplete_or_inconsistent_audit(change):
    folds = ledger._read("grouped_subspace")["folds"]
    replay = ledger._read("subspace_replay")
    row = replay["partitions"][-1]
    if change == "gap":
        row["spectrum"]["gaps"]["top12"] = 1e-11
    elif change == "support":
        row["missing"] -= 1
    elif change == "ridge":
        row["max_error"]["ridge"] = 1e-7
    elif change == "matched":
        row["controls"]["open_Vraw"] = 2e-10
    elif change == "held":
        row["held"].reverse()
    else:
        replay["max_subspace_error"] = 1e-9
    with pytest.raises(ValueError):
        ledger._partitions(replay, folds)
