"""Synthetic boundary checks for the fit-only AB decision."""

import pytest

from scripts.next_hl.direction import CONTROLS, NAMES, REFS, gate


def fixture():
    names = REFS + NAMES
    s = {k: dict(auroc=.9, by_class=dict(MI=0., STTC=0.)) for k in names}
    s["AB"] = dict(delta=.001, positive_folds=4, auroc=.9001,
                   by_class=dict(MI=.001, STTC=.002, CD=-.002))
    fixed = {k: dict(MI=float(k == "AB")) for k in names}
    folds = {k: [dict(macro=dict(auroc=.9 + .001 * (k == "AB" and i < 3))) for i in range(5)]
             for k in ("P", "AB")}
    data = dict(summary=s, folds=folds, matched_grid=dict(mean=fixed))
    groups = {g: dict(mean_rate={k: .05 if k == "AB" else .1 for k in names})
              for g in ("MI_norm", "MI_only", "STTC_MI", "MI_only_HYP_neg")}
    return data, dict(groups=groups)


@pytest.mark.parametrize("arm", CONTROLS)
@pytest.mark.parametrize("field", ("auroc", "MI", "fixed"))
def test_all_five_controls_strict(arm, field):
    data, cases = fixture()
    assert gate(data, cases)["pass_fit"]
    summary = data["summary"]
    if field == "auroc":
        summary[arm]["auroc"] = summary["AB"]["auroc"]
    elif field == "MI":
        summary[arm]["by_class"]["MI"] = summary["AB"]["by_class"]["MI"]
    else:
        data["matched_grid"]["mean"][arm]["MI"] = 1.
    assert not gate(data, cases)["pass_fit"]


@pytest.mark.parametrize("group,arm,allow", [
    ("STTC_MI", "T", False), ("MI_only", "T", False), ("MI_only", "P", True),
    ("STTC_MI", "P", True), ("MI_norm", "P", False), ("MI_only_HYP_neg", "ABoff", False),
    ("MI_only", "ABoff", False), ("MI_only", "ABalt", False)])
def test_groups(group, arm, allow):
    data, cases = fixture()
    rates = cases["groups"][group]["mean_rate"]
    rates[arm] = rates["AB"]
    assert gate(data, cases)["pass_fit"] is allow
    rates[arm] = None
    assert not gate(data, cases)["pass_fit"]


def test_deletions_cannot_win_and_insufficient_folds_fail():
    data, cases = fixture()
    for key in ("ABq", "ABs"):
        data["summary"][key]["auroc"] = 1.
    assert gate(data, cases)["pass_fit"]
    data["folds"]["AB"][2] = data["folds"]["P"][2]
    assert not gate(data, cases)["pass_fit"]
