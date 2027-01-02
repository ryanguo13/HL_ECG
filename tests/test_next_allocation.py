"""Registered AP conditions only, using synthetic summaries and folds."""

from copy import deepcopy

import pytest

from scripts.next_hl import allocation as ap


def example():
    names = ap.REFS + ap.NAMES
    summary, folds, same = {}, {}, {}
    for k in names:
        by = dict(MI=0., STTC=0., CD=0., HYP=0., NORM=0.)
        if k in ("AP", "AC", "APbase", "APoff"):
            by.update(MI=.001, HYP=.0005, STTC=.001 if k == "AP" else .0005)
        value = .936 if k == "AP" else .935
        summary[k] = dict(by_class=by, auroc=value, positive_folds=4, delta=.001)
        folds[k] = [dict(fold=i, macro=dict(auroc=value)) for i in ap.FOLDS]
        same[k] = dict(STTC=.875 if k == "AP" else .625, HYP=.875)
    groups = {g: dict(mean_rate={k: .12 for k in names},
                      folds=[dict(outer=i, positive=2, negative=3, pairs=6) for i in ap.FOLDS])
              for g in ("MI_only", "STTC_MI", "MI_norm", "HYP_no_STTC")}
    groups["MI_only"]["mean_rate"]["T"] = .13
    groups["STTC_MI"]["mean_rate"]["AP"] = .10
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=same)), dict(groups=groups)


def test_single_candidate_and_nonbinding_ablation_results():
    assert ap.REFS == ("T", "K", "P", "AC")
    assert ap.NAMES == ("AP", "APabs", "APsort", "APbase", "APq", "APr", "APoff")
    assert ap.CONTROLS == ("APabs", "APsort", "APbase", "APoff")
    assert ap.STTC_CONTROLS == ("APbase", "APoff")
    data, cases = example()
    for k in ("APq", "APr"):
        data["summary"][k].update(auroc=.99, by_class=dict(STTC=.1, HYP=.1))
        data["matched_grid"]["mean"][k] = dict(STTC=.99, HYP=.99)
        cases["groups"]["STTC_MI"]["mean_rate"][k] = .01
    cases["groups"]["STTC_MI"]["mean_rate"]["APabs"] = .01
    decision = ap.gate(data, cases)
    assert decision["pass_fit"] and len(decision["checks"]) == 42


@pytest.mark.parametrize("name", ap.CONTROLS)
@pytest.mark.parametrize("metric", ("macro", "sttc_hyp", "fixed_sttc_hyp"))
def test_mechanisms_require_strict_macro_and_two_class_means(name, metric):
    data, cases = example()
    if metric == "macro":
        data["summary"][name]["auroc"] = data["summary"]["AP"]["auroc"]
    else:
        if metric == "sttc_hyp":
            table = {k: r["by_class"] for k, r in data["summary"].items()}
        else:
            table = data["matched_grid"]["mean"]
        # The mean can win while the separate AL HYP protection still vetoes AP.
        table["AP"].update(STTC=.875, HYP=.75)
        table[name].update(STTC=.625, HYP=.875)
        checks = ap.gate(data, cases)["checks"]
        expected = {"hyp_AL"} if metric == "sttc_hyp" and name == "APbase" else set()
        assert {k for k, ok in checks.items() if not ok} == expected
        table[name]["STTC"] = .75
    decision = ap.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"][metric + "_" + name]


@pytest.mark.parametrize("group,ref,equality", (
    ("MI_only", "APbase", True), ("MI_norm", "APbase", True), ("HYP_no_STTC", "APbase", True),
    ("MI_only", "T", False), ("MI_only", "AC", True), ("MI_norm", "AC", True),
    ("HYP_no_STTC", "AC", True), ("STTC_MI", "T", False), ("STTC_MI", "AC", False),
    ("STTC_MI", "APbase", False), ("STTC_MI", "APoff", False)))
def test_group_equality_and_empty_support(group, ref, equality):
    data, cases = example()
    rates = cases["groups"][group]["mean_rate"]
    rates[ref] = rates["AP"]
    assert ap.gate(data, cases)["pass_fit"] is equality
    rates[ref] -= .000001
    assert not ap.gate(data, cases)["pass_fit"]
    rates[ref] = None
    assert not ap.gate(data, cases)["pass_fit"]


def test_no_sttc_hyp_guard_uses_its_own_unrounded_rate():
    from math import nextafter

    data, cases = example()
    data["summary"]["AP"]["by_class"]["HYP"] = .002
    rates = cases["groups"]["HYP_no_STTC"]["mean_rate"]
    assert rates["AP"] == rates["AC"] and ap.gate(data, cases)["pass_fit"]
    rates["AP"] = nextafter(rates["AC"], 1.)
    decision = ap.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, ok in decision["checks"].items() if not ok] == ["hyp_no_sttc_AC", "hyp_no_sttc_AL"]
    del cases["groups"]["HYP_no_STTC"]
    checks = ap.gate(data, cases)["checks"]
    assert not checks["support"] and not checks["hyp_no_sttc_AC"] and not checks["hyp_no_sttc_AL"]


@pytest.mark.parametrize("group", ("STTC_MI", "HYP_no_STTC", "MI_only", "MI_norm"))
@pytest.mark.parametrize("side", ("positive", "negative"))
def test_empty_fold_cannot_hide_behind_a_finite_mean(group, side):
    data, cases = example()
    part = cases["groups"][group]["folds"][3]
    part[side] = part["pairs"] = 0
    decision = ap.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"]["support"]


@pytest.mark.parametrize("label,ref,equality", (
    ("MI", "APbase", True), ("STTC", "APbase", False), ("HYP", "APbase", True),
    ("MI", "T", False), ("STTC", "T", False), ("MI", "AC", True),
    ("MI", "P", False), ("MI", "K", False), ("STTC", "AC", False), ("HYP", "AC", True)))
def test_class_protection_and_strict_gains(label, ref, equality):
    data, cases = example()
    table = data["summary"]
    table[ref]["by_class"][label] = table["AP"]["by_class"][label]
    assert ap.gate(data, cases)["pass_fit"] is equality
    table[ref]["by_class"][label] += .00001
    assert not ap.gate(data, cases)["pass_fit"]


def test_fold_counts_and_macro_thresholds():
    data, cases = example()
    s = data["summary"]["AP"]
    s["auroc"] = data["summary"]["AC"]["auroc"] + .0001
    s["by_class"]["CD"] = -.002
    for row in data["folds"]["AP"][:2]:
        row["macro"]["auroc"] = .935
    assert ap.gate(data, cases)["pass_fit"]
    s.update(delta=.000999, positive_folds=3, auroc=.935099)
    s["by_class"]["CD"] = -.00201
    data["folds"]["AP"][2]["macro"]["auroc"] = .935
    checks = ap.gate(data, cases)["checks"]
    assert {k for k, v in checks.items() if not v} == {
        "macro_T", "folds_T", "class_floor", "macro_AC", "folds_AC", "macro_AL", "folds_AL"}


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
    old["AL"] = old["APbase"]
    grid["folds"]["AL"] = grid["folds"]["APbase"]
    old_grid = deepcopy(grid)
    monkeypatch.setattr(ap, "_read", lambda _: dict(folds=old, matched_grid=old_grid))
    arm = data["folds"]["AP"][0]
    arm["classes"]["STTC"] += .01
    ap._check(data)
    arm["classes"]["MI"] += .001
    with pytest.raises(ValueError, match="same selected grid"):
        ap._check(data)
    arm["chosen"] = [1., 10.]
    ap._check(data)
    grid["folds"]["AP"][0]["MI"] += .001
    with pytest.raises(ValueError, match="fixed-grid"):
        ap._check(data)
    grid["folds"]["AP"][0]["MI"] = .92
    data["folds"]["APbase"][2]["classes"]["STTC"] += .01
    with pytest.raises(ValueError, match="APbase"):
        ap._check(data)
    data["folds"]["APbase"][2]["classes"]["STTC"] = .85
    grid["folds"]["APbase"][1]["HYP"] += .01
    with pytest.raises(ValueError, match="fixed grid"):
        ap._check(data)
    grid["folds"]["APbase"][1]["HYP"] = .88
    data["folds"]["APoff"][2]["classes"]["STTC"] += .001
    with pytest.raises(ValueError, match="APoff"):
        ap._check(data)


def test_al_is_required_on_sttc_mi_but_abs_and_sort_are_not():
    data, cases = example()
    rates = cases["groups"]["STTC_MI"]["mean_rate"]
    rates["APabs"] = rates["APsort"] = .001
    assert ap.gate(data, cases)["pass_fit"]
    rates["APbase"] = rates["AP"]
    decision = ap.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, value in decision["checks"].items() if not value] == ["sttc_mi_AL", "sttc_mi_APbase"]


def test_all_stage_entrypoints_use_only_allocation_arms_and_outputs(monkeypatch):
    from scripts.next_hl import allocation_design as design, allocation_fit as fit

    calls = []
    monkeypatch.setattr(fit, "run", lambda replay=False: calls.append(("run", replay)))
    monkeypatch.setattr(ap, "score", lambda: calls.append("score"))
    monkeypatch.setattr(ap, "locked", lambda: calls.append("lock"))
    monkeypatch.setattr(ap, "publish", lambda name, data: calls.append(name))
    monkeypatch.setattr(design, "source", lambda name: name.encode())
    monkeypatch.setattr(ap.deploy, "_audit", lambda phase, sources: calls.append((phase, tuple(sources))))
    for stage in ("fit", "score", "replay", "deploy"):
        ap.main(stage)
    assert calls == [("run", False), "score", "lock", ("run", True), "allocation_replay",
                     "lock", ("allocation", ap.NAMES), "deploy_allocation"]
    with pytest.raises(ValueError, match="Unknown AP stage"):
        ap.main("dev")
    monkeypatch.setattr(design, "NAMES", ap.NAMES[::-1])
    with pytest.raises(ValueError, match="arm order"):
        ap.main("fit")


@pytest.mark.parametrize("ref,label", [("AC", "AC"), ("APbase", "AL")])
def test_macro_margin_and_fold_count_apply_to_each_winner_separately(ref, label):
    from math import nextafter

    data, cases = example()
    data["summary"][ref]["auroc"] = .9359
    # Step the candidate across the actual floating-point threshold. Adding
    # .0001 to the next representable reference can still round to .936.
    margin = data["summary"][ref]["auroc"] + .0001
    data["summary"]["AP"]["auroc"] = margin
    for row in data["folds"][ref][:2]:
        row["macro"]["auroc"] = .936
    assert ap.gate(data, cases)["pass_fit"]
    data["summary"]["AP"]["auroc"] = nextafter(margin, 0.)
    data["folds"][ref][2]["macro"]["auroc"] = .936
    checks = ap.gate(data, cases)["checks"]
    assert {k for k, value in checks.items() if not value} == {"macro_" + label, "folds_" + label}


@pytest.mark.parametrize("arm", ["APbase", "APoff"])
def test_tiny_prediction_drift_cannot_hide_a_changed_pair_or_decision(monkeypatch, arm):
    import numpy as np

    y = np.tile([[True], [False]], (5, 5))
    raw = np.zeros((2, 2, 5))
    prob = np.full_like(raw, .5)
    monkeypatch.setattr(ap.warp, "locked", lambda: {"AL": [], "AC": []})
    monkeypatch.setattr(ap.constraint_pairs, "index", lambda: (y, np.repeat(ap.FOLDS, 2)))
    monkeypatch.setattr(ap.constraint_pairs, "_load", lambda names, *args: (
        (raw, prob) if names[1] == arm else (np.zeros_like(raw), np.zeros_like(prob))))
    ap._same_scores({"APbase": [], "APoff": []})
    raw[0, 0, 2] += 1e-14
    with pytest.raises(ValueError, match="same pairs"):
        ap._same_scores({"APbase": [], "APoff": []})
    raw.fill(0.)
    prob[0, 1, 4] += 1e-14
    with pytest.raises(ValueError, match="held-out predictions"):
        ap._same_scores({"APbase": [], "APoff": []})
