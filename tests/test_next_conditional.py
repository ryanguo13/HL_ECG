"""Decision boundaries fixed by the AD registration, with synthetic scores."""

import pytest

from scripts.next_hl.conditional import NAMES, REFS, gate


def example():
    names = REFS + NAMES
    baseline = {k: .937 if k in ("AD", "ADnoD") else .935 for k in names}
    baseline["ADnoD"] += .0001
    summary, folds, same = {}, {}, {}
    for k, value in baseline.items():
        by_class = dict(MI=value-.935, STTC=0 if k == "T" else .0005, CD=0, HYP=0, NORM=0)
        summary[k] = dict(by_class=by_class, auroc=value, positive_folds=4, delta=.001)
        folds[k] = [dict(macro=dict(auroc=value)) for _ in range(5)]
        same[k] = dict(MI=value)
    groups = {g: dict(mean_rate={k: .12 for k in names}) for g in ("MI_only", "STTC_MI", "MI_norm")}
    groups["MI_only"]["mean_rate"]["AD"] = .11
    groups["STTC_MI"]["mean_rate"]["T"] = .13
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=same)), dict(groups=groups)


def test_one_candidate_and_nonbinding_diagonal_deletion():
    data, cases = example()
    decision = gate(data, cases)
    assert set(decision) == {"pass_fit", "checks"}
    assert decision["pass_fit"] and len(decision["checks"]) == 33
    data["summary"]["AD"]["auroc"] = .93509
    assert not gate(data, cases)["checks"]["macro_AC"]
    data["summary"]["AD"]["by_class"]["STTC"] = .0004
    assert not gate(data, cases)["checks"]["sttc_AC"]


@pytest.mark.parametrize("control", ("ADshift", "ADdup", "ADmean", "ADcov", "ADoff"))
@pytest.mark.parametrize("metric", ("macro", "mi", "fixed_mi"))
def test_strict_mechanism(control, metric):
    data, cases = example()
    if metric == "macro":
        data["summary"][control]["auroc"] = data["summary"]["AD"]["auroc"]
    elif metric == "mi":
        data["summary"][control]["by_class"]["MI"] = data["summary"]["AD"]["by_class"]["MI"]
    else:
        data["matched_grid"]["mean"][control] = data["matched_grid"]["mean"]["AD"]
    decision = gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"][metric+"_"+control]


@pytest.mark.parametrize("group,ref,allow_equal", (
    ("MI_only", "T", False), ("MI_only", "AC", False), ("MI_only", "ADshift", False),
    ("MI_only", "ADcov", False), ("MI_norm", "AC", True),
    ("STTC_MI", "T", False), ("STTC_MI", "AC", True)))
def test_missing_tied_and_worse_groups(group, ref, allow_equal):
    data, cases = example()
    rate = cases["groups"][group]["mean_rate"]
    rate[ref] = rate["AD"]
    assert gate(data, cases)["pass_fit"] == allow_equal
    rate[ref] -= .00001
    assert not gate(data, cases)["pass_fit"]
    rate[ref] = None
    assert not gate(data, cases)["pass_fit"]


def test_folds_and_floor():
    data, cases = example()
    for row in data["folds"]["AD"][:2]:
        row["macro"]["auroc"] = .935
    data["summary"]["AD"]["by_class"]["CD"] = -.002
    assert gate(data, cases)["pass_fit"]
    data["folds"]["AD"][2]["macro"]["auroc"] = .935
    assert not gate(data, cases)["checks"]["folds_AC"]
    data["summary"]["AD"]["by_class"]["CD"] = -.0021
    assert not gate(data, cases)["checks"]["class_floor"]
