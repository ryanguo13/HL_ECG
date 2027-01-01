"""Registered AI conditions only, using synthetic summaries and folds."""

from copy import deepcopy

import pytest

from scripts.next_hl import bend as ai


def example():
    names = ai.REFS + ai.NAMES
    summary, folds, same = {}, {}, {}
    for k in names:
        by = dict(MI=0., STTC=0., CD=0., HYP=0., NORM=0.)
        if k in ("AI", "AC", "AIoff"):
            by.update(MI=.001, HYP=.0005, STTC=.001 if k == "AI" else .0005)
        value = .936 if k == "AI" else .935
        summary[k] = dict(by_class=by, auroc=value, positive_folds=4, delta=.001)
        folds[k] = [dict(fold=i, macro=dict(auroc=value)) for i in ai.FOLDS]
        same[k] = dict(STTC=.875 if k == "AI" else .625, HYP=.875)
    groups = {g: dict(mean_rate={k: .12 for k in names},
                      folds=[dict(outer=i, positive=2, negative=3, pairs=6) for i in ai.FOLDS])
              for g in ("MI_only", "STTC_MI", "MI_norm", "HYP_no_STTC")}
    groups["MI_only"]["mean_rate"]["T"] = .13
    groups["STTC_MI"]["mean_rate"]["AI"] = .10
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=same)), dict(groups=groups)


def test_single_candidate_and_nonbinding_ablation_results():
    assert ai.REFS == ("T", "K", "P", "AC")
    assert ai.NAMES == ("AI", "AIshift", "AIsym", "AIsame", "AIq", "AIr", "AIoff")
    assert ai.CONTROLS == ("AIshift", "AIsym", "AIsame", "AIoff")
    assert ai.STTC_CONTROLS == ("AIsame", "AIoff")
    data, cases = example()
    for k in ("AIq", "AIr"):
        data["summary"][k].update(auroc=.99, by_class=dict(STTC=.1, HYP=.1))
        data["matched_grid"]["mean"][k] = dict(STTC=.99, HYP=.99)
        cases["groups"]["STTC_MI"]["mean_rate"][k] = .01
    cases["groups"]["STTC_MI"]["mean_rate"]["AIshift"] = .01
    decision = ai.gate(data, cases)
    assert decision["pass_fit"] and len(decision["checks"]) == 32


@pytest.mark.parametrize("name", ai.CONTROLS)
@pytest.mark.parametrize("metric", ("macro", "sttc_hyp", "fixed_sttc_hyp"))
def test_mechanisms_require_strict_macro_and_two_class_means(name, metric):
    data, cases = example()
    if metric == "macro":
        data["summary"][name]["auroc"] = data["summary"]["AI"]["auroc"]
    else:
        if metric == "sttc_hyp":
            table = {k: r["by_class"] for k, r in data["summary"].items()}
        else:
            table = data["matched_grid"]["mean"]
        # A higher competing HYP alone need not veto a higher AI arithmetic mean.
        table["AI"].update(STTC=.875, HYP=.75)
        table[name].update(STTC=.625, HYP=.875)
        assert ai.gate(data, cases)["pass_fit"]
        table[name]["STTC"] = .75
    decision = ai.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"][metric + "_" + name]


@pytest.mark.parametrize("group,ref,equality", (
    ("MI_only", "T", False), ("MI_only", "AC", True), ("MI_norm", "AC", True),
    ("STTC_MI", "T", False), ("STTC_MI", "AC", False),
    ("STTC_MI", "AIsame", False), ("STTC_MI", "AIoff", False)))
def test_group_equality_and_empty_support(group, ref, equality):
    data, cases = example()
    rates = cases["groups"][group]["mean_rate"]
    rates[ref] = rates["AI"]
    assert ai.gate(data, cases)["pass_fit"] is equality
    rates[ref] -= .000001
    assert not ai.gate(data, cases)["pass_fit"]
    rates[ref] = None
    assert not ai.gate(data, cases)["pass_fit"]


@pytest.mark.parametrize("group", ("STTC_MI", "HYP_no_STTC", "MI_only", "MI_norm"))
@pytest.mark.parametrize("side", ("positive", "negative"))
def test_empty_fold_cannot_hide_behind_a_finite_mean(group, side):
    data, cases = example()
    part = cases["groups"][group]["folds"][3]
    part[side] = part["pairs"] = 0
    decision = ai.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"]["support"]


@pytest.mark.parametrize("label,ref,equality", (
    ("MI", "T", False), ("STTC", "T", False), ("MI", "AC", True),
    ("MI", "P", False), ("MI", "K", False), ("STTC", "AC", False), ("HYP", "AC", True)))
def test_class_protection_and_strict_gains(label, ref, equality):
    data, cases = example()
    table = data["summary"]
    table[ref]["by_class"][label] = table["AI"]["by_class"][label]
    assert ai.gate(data, cases)["pass_fit"] is equality
    table[ref]["by_class"][label] += .00001
    assert not ai.gate(data, cases)["pass_fit"]


def test_fold_counts_and_macro_thresholds():
    data, cases = example()
    s = data["summary"]["AI"]
    s["auroc"] = data["summary"]["AC"]["auroc"] + .0001
    s["by_class"]["CD"] = -.002
    for row in data["folds"]["AI"][:2]:
        row["macro"]["auroc"] = .935
    assert ai.gate(data, cases)["pass_fit"]
    s.update(delta=.000999, positive_folds=3, auroc=.935099)
    s["by_class"]["CD"] = -.00201
    data["folds"]["AI"][2]["macro"]["auroc"] = .935
    checks = ai.gate(data, cases)["checks"]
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
    old["AG"] = old["AIsame"]
    grid["folds"]["AG"] = grid["folds"]["AIsame"]
    old_grid = deepcopy(grid)
    monkeypatch.setattr(ai, "_read", lambda _: dict(folds=old, matched_grid=old_grid))
    arm = data["folds"]["AI"][0]
    arm["classes"]["STTC"] += .01
    ai._check(data)
    arm["classes"]["MI"] += .001
    with pytest.raises(ValueError, match="same selected grid"):
        ai._check(data)
    arm["chosen"] = [1., 10.]
    ai._check(data)
    grid["folds"]["AI"][0]["MI"] += .001
    with pytest.raises(ValueError, match="fixed-grid"):
        ai._check(data)
    grid["folds"]["AI"][0]["MI"] = .92
    data["folds"]["AIsame"][2]["classes"]["STTC"] += .01
    with pytest.raises(ValueError, match="AIsame"):
        ai._check(data)
    data["folds"]["AIsame"][2]["classes"]["STTC"] = .85
    grid["folds"]["AIsame"][1]["HYP"] += .01
    with pytest.raises(ValueError, match="fixed grid"):
        ai._check(data)
    grid["folds"]["AIsame"][1]["HYP"] = .88
    data["folds"]["AIoff"][2]["classes"]["STTC"] += .001
    with pytest.raises(ValueError, match="AIoff"):
        ai._check(data)


def test_same_phase_is_required_on_sttc_mi_but_shift_and_sym_are_not():
    data, cases = example()
    rates = cases["groups"]["STTC_MI"]["mean_rate"]
    rates["AIshift"] = rates["AIsym"] = .001
    assert ai.gate(data, cases)["pass_fit"]
    rates["AIsame"] = rates["AI"]
    decision = ai.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, value in decision["checks"].items() if not value] == ["sttc_mi_AIsame"]


def test_all_stage_entrypoints_use_only_bend_arms_and_outputs(monkeypatch):
    from scripts.next_hl import bend_design as design, bend_fit as fit

    calls = []
    monkeypatch.setattr(fit, "run", lambda replay=False: calls.append(("run", replay)))
    monkeypatch.setattr(ai, "score", lambda: calls.append("score"))
    monkeypatch.setattr(ai, "locked", lambda: calls.append("lock"))
    monkeypatch.setattr(ai, "publish", lambda name, data: calls.append(name))
    monkeypatch.setattr(design, "source", lambda name: name.encode())
    monkeypatch.setattr(ai.deploy, "_audit", lambda phase, sources: calls.append((phase, tuple(sources))))
    for stage in ("fit", "score", "replay", "deploy"):
        ai.main(stage)
    assert calls == [("run", False), "score", "lock", ("run", True), "bend_replay",
                     "lock", ("bend", ai.NAMES), "deploy_bend"]
    with pytest.raises(ValueError, match="Unknown AI stage"):
        ai.main("dev")
    monkeypatch.setattr(design, "NAMES", ai.NAMES[::-1])
    with pytest.raises(ValueError, match="arm order"):
        ai.main("fit")
