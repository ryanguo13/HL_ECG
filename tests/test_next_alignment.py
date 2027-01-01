"""Registered AF conditions only, using synthetic summaries and folds."""

from copy import deepcopy

import pytest

from scripts.next_hl import alignment as af


def example():
    names = af.REFS + af.NAMES
    summary, folds, same = {}, {}, {}
    for k in names:
        by = dict(MI=0., STTC=0., CD=0., HYP=0., NORM=0.)
        if k in ("AF", "AC", "AFoff"):
            by.update(MI=.001, HYP=.0005, STTC=.001 if k == "AF" else .0005)
        value = .936 if k == "AF" else .935
        summary[k] = dict(by_class=by, auroc=value, positive_folds=4, delta=.001)
        folds[k] = [dict(fold=i, macro=dict(auroc=value)) for i in af.FOLDS]
        same[k] = dict(STTC=.875 if k == "AF" else .625, HYP=.875)
    groups = {g: dict(mean_rate={k: .12 for k in names},
                      folds=[dict(outer=i, positive=2, negative=3, pairs=6) for i in af.FOLDS])
              for g in ("MI_only", "STTC_MI", "MI_norm")}
    groups["MI_only"]["mean_rate"]["T"] = .13
    groups["STTC_MI"]["mean_rate"]["AF"] = .10
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=same)), dict(groups=groups)


def test_single_candidate_and_nonbinding_ablation_results():
    assert af.REFS == ("T", "K", "P", "AC")
    assert af.NAMES == ("AF", "AFturn", "AFqrank", "AFrrank", "AFdot", "AFwedge", "AFoff")
    assert af.CONTROLS == ("AFturn", "AFqrank", "AFoff")
    assert af.STTC_CONTROLS == ("AFturn", "AFoff")
    data, cases = example()
    for k in ("AFrrank", "AFdot", "AFwedge"):
        data["summary"][k].update(auroc=.99, by_class=dict(STTC=.1, HYP=.1))
        data["matched_grid"]["mean"][k] = dict(STTC=.99, HYP=.99)
        cases["groups"]["STTC_MI"]["mean_rate"][k] = .01
    cases["groups"]["STTC_MI"]["mean_rate"]["AFqrank"] = .01
    decision = af.gate(data, cases)
    assert decision["pass_fit"] and len(decision["checks"]) == 29


@pytest.mark.parametrize("name", af.CONTROLS)
@pytest.mark.parametrize("metric", ("macro", "sttc_hyp", "fixed_sttc_hyp"))
def test_mechanisms_require_strict_macro_and_two_class_means(name, metric):
    data, cases = example()
    if metric == "macro":
        data["summary"][name]["auroc"] = data["summary"]["AF"]["auroc"]
    else:
        if metric == "sttc_hyp":
            table = {k: r["by_class"] for k, r in data["summary"].items()}
        else:
            table = data["matched_grid"]["mean"]
        # A higher competing HYP alone need not veto a higher AF arithmetic mean.
        table["AF"].update(STTC=.875, HYP=.75)
        table[name].update(STTC=.625, HYP=.875)
        assert af.gate(data, cases)["pass_fit"]
        table[name]["STTC"] = .75
    decision = af.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"][metric + "_" + name]


@pytest.mark.parametrize("group,ref,equality", (
    ("MI_only", "T", False), ("MI_only", "AC", True), ("MI_norm", "AC", True),
    ("STTC_MI", "T", False), ("STTC_MI", "AC", False),
    ("STTC_MI", "AFturn", False), ("STTC_MI", "AFoff", False)))
def test_group_equality_and_empty_support(group, ref, equality):
    data, cases = example()
    rates = cases["groups"][group]["mean_rate"]
    rates[ref] = rates["AF"]
    assert af.gate(data, cases)["pass_fit"] is equality
    rates[ref] -= .000001
    assert not af.gate(data, cases)["pass_fit"]
    rates[ref] = None
    assert not af.gate(data, cases)["pass_fit"]


@pytest.mark.parametrize("side", ("positive", "negative"))
def test_empty_fold_cannot_hide_behind_a_finite_mean(side):
    data, cases = example()
    part = cases["groups"]["STTC_MI"]["folds"][3]
    part[side] = part["pairs"] = 0
    decision = af.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"]["support"]


@pytest.mark.parametrize("label,ref,equality", (
    ("MI", "T", False), ("STTC", "T", False), ("MI", "AC", True),
    ("MI", "P", False), ("MI", "K", False), ("STTC", "AC", False), ("HYP", "AC", True)))
def test_class_protection_and_strict_gains(label, ref, equality):
    data, cases = example()
    table = data["summary"]
    table[ref]["by_class"][label] = table["AF"]["by_class"][label]
    assert af.gate(data, cases)["pass_fit"] is equality
    table[ref]["by_class"][label] += .00001
    assert not af.gate(data, cases)["pass_fit"]


def test_fold_counts_and_macro_thresholds():
    data, cases = example()
    s = data["summary"]["AF"]
    s["auroc"] = data["summary"]["AC"]["auroc"] + .0001
    s["by_class"]["CD"] = -.002
    for row in data["folds"]["AF"][:2]:
        row["macro"]["auroc"] = .935
    assert af.gate(data, cases)["pass_fit"]
    s.update(delta=.000999, positive_folds=3, auroc=.935099)
    s["by_class"]["CD"] = -.00201
    data["folds"]["AF"][2]["macro"]["auroc"] = .935
    checks = af.gate(data, cases)["checks"]
    assert {k for k, v in checks.items() if not v} == {
        "macro_T", "folds_T", "class_floor", "macro_AC", "folds_AC"}


def test_closed_classes_only_compared_at_same_grid_and_off_reproduces_ac(monkeypatch):
    data, _ = example()
    for name, rows in data["folds"].items():
        for row in rows:
            classes = dict(NORM=.9, MI=.92, STTC=.85, CD=.93, HYP=.88)
            row.update(chosen=[10., 10.], classes=classes, groups={}, decisions={})
    grid = data["matched_grid"]
    grid.update(grid=[10, 10], folds={k: [dict(r["classes"]) for r in rows]
                                     for k, rows in data["folds"].items()})
    old = deepcopy(data["folds"])
    monkeypatch.setattr(af, "_read", lambda _: dict(folds=old))
    arm = data["folds"]["AF"][0]
    arm["classes"]["STTC"] += .01
    af._check(data)
    arm["classes"]["MI"] += .001
    with pytest.raises(ValueError, match="same selected grid"):
        af._check(data)
    arm["chosen"] = [1., 10.]
    af._check(data)
    grid["folds"]["AF"][0]["MI"] += .001
    with pytest.raises(ValueError, match="fixed-grid"):
        af._check(data)
    grid["folds"]["AF"][0]["MI"] = .92
    data["folds"]["AFoff"][2]["classes"]["STTC"] += .001
    with pytest.raises(ValueError, match="AFoff"):
        af._check(data)
