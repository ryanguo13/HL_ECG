"""Synthetic AC decision boundaries. No fit predictions or report files needed."""

import pytest

from scripts.next_hl import cross


def fixture():
    names = cross.REFS + cross.NAMES
    s = {k: dict(auroc=.9, by_class=dict(MI=0., STTC=0.)) for k in names}
    s["AC"] = dict(delta=.001, positive_folds=4, auroc=.9001,
                   by_class=dict(MI=.001, STTC=.002, CD=-.002))
    fixed = {k: dict(MI=float(k == "AC")) for k in names}
    folds = {k: [dict(macro=dict(auroc=.9 + .001 * (k == "AC" and i < 3))) for i in range(5)]
             for k in ("P", "AC")}
    groups = {g: dict(mean_rate={k: .05 if k == "AC" else .1 for k in names})
              for g in ("MI_norm", "MI_only", "STTC_MI", "MI_only_HYP_neg", "MI_other_rest")}
    return dict(summary=s, folds=folds, matched_grid=dict(mean=fixed)), dict(groups=groups)


@pytest.mark.parametrize("arm", ["ACshift", "ACabs", "ACrms", "ACdiag", "ACoff"])
@pytest.mark.parametrize("field", ["macro", "mi", "fixed_mi"])
def test_all_five_controls_strict(arm, field):
    data, cases = fixture()
    assert cross.gate(data, cases)["pass_fit"]
    s = data["summary"]
    if field == "macro":
        s[arm]["auroc"] = s["AC"]["auroc"]
    elif field == "mi":
        s[arm]["by_class"]["MI"] = s["AC"]["by_class"]["MI"]
    else:
        data["matched_grid"]["mean"][arm]["MI"] = 1.
    result = cross.gate(data, cases)
    assert not result["pass_fit"]
    assert [k for k, value in result["checks"].items() if not value] == [field + "_" + arm]


@pytest.mark.parametrize("group,arm,allow", [
    ("STTC_MI", "T", False), ("MI_only", "T", False), ("MI_only", "P", True),
    ("STTC_MI", "P", True), ("MI_norm", "P", False), ("MI_only", "ACshift", False),
    ("MI_only", "ACdiag", False), ("MI_only", "ACoff", False)])
def test_group_boundaries_and_empty_support(group, arm, allow):
    data, cases = fixture()
    rates = cases["groups"][group]["mean_rate"]
    rates[arm] = rates["AC"]
    assert cross.gate(data, cases)["pass_fit"] is allow
    rates[arm] = .049
    assert not cross.gate(data, cases)["pass_fit"]
    rates[arm] = None
    assert not cross.gate(data, cases)["pass_fit"]
    rates[arm], rates["AC"] = .1, None
    assert not cross.gate(data, cases)["pass_fit"]


def test_attribution_only_controls_cannot_win_or_veto():
    data, cases = fixture()
    for key in ("ACraw", "ACcross"):
        data["summary"][key].update(auroc=1., by_class=dict(MI=.1, STTC=.1))
        data["matched_grid"]["mean"][key]["MI"] = 1.
    for key in ("ACraw", "ACcross", "ACabs", "ACrms"):
        cases["groups"]["MI_only"]["mean_rate"][key] = 0.
    cases["groups"]["MI_only_HYP_neg"]["mean_rate"]["ACoff"] = 0.
    assert cross.gate(data, cases)["pass_fit"]
    assert cross.CONTROLS == ("ACshift", "ACabs", "ACrms", "ACdiag", "ACoff")
    assert cross.ONLY_CONTROLS == ("ACshift", "ACdiag", "ACoff")


@pytest.mark.parametrize("name", ["macro", "folds", "class_floor", "macro_P", "folds_P",
                                  "mi_T", "mi_P", "mi_K", "sttc_T"])
def test_reference_margins_and_class_protection(name):
    data, cases = fixture()
    s = data["summary"]
    if name == "macro":
        s["AC"]["delta"] -= 1e-12
    elif name == "folds":
        s["AC"]["positive_folds"] = 3
    elif name == "class_floor":
        s["AC"]["by_class"]["CD"] -= 1e-12
    elif name == "macro_P":
        s["P"]["auroc"] += 1e-12
    elif name == "folds_P":
        data["folds"]["AC"][2] = data["folds"]["P"][2]
    else:
        key, ref = name.split("_")
        s[ref]["by_class"][key.upper()] = s["AC"]["by_class"][key.upper()]
    result = cross.gate(data, cases)
    assert not result["pass_fit"]
    assert [k for k, v in result["checks"].items() if not v] == [name]
