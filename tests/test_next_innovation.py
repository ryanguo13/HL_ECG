"""Registered AO conditions only, using synthetic summaries and folds."""

from copy import deepcopy

import pytest

from scripts.next_hl import innovation as ao


def example():
    names = ao.REFS + ao.NAMES
    summary, folds, same = {}, {}, {}
    for k in names:
        by = dict(MI=0., STTC=0., CD=0., HYP=0., NORM=0.)
        if k in ("AO", "AC", "AObase", "AOoff"):
            by.update(MI=.001, HYP=.0005, STTC=.001 if k == "AO" else .0005)
        value = .936 if k == "AO" else .935
        summary[k] = dict(by_class=by, auroc=value, positive_folds=4, delta=.001)
        folds[k] = [dict(fold=i, macro=dict(auroc=value)) for i in ao.FOLDS]
        same[k] = dict(STTC=.875 if k == "AO" else .625, HYP=.875)
    groups = {g: dict(mean_rate={k: .12 for k in names},
                      folds=[dict(outer=i, positive=2, negative=3, pairs=6) for i in ao.FOLDS])
              for g in ("MI_only", "STTC_MI", "MI_norm", "HYP_no_STTC")}
    groups["MI_only"]["mean_rate"]["T"] = .13
    groups["STTC_MI"]["mean_rate"]["AO"] = .10
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=same)), dict(groups=groups)


def test_single_candidate_and_nonbinding_ablation_results():
    assert ao.REFS == ("T", "K", "P", "AC")
    assert ao.NAMES == ("AO", "AOshift", "AOsort", "AObase", "AOq", "AOr", "AOoff")
    assert ao.CONTROLS == ("AOshift", "AOsort", "AObase", "AOoff")
    assert ao.STTC_CONTROLS == ("AObase", "AOoff")
    data, cases = example()
    for k in ("AOq", "AOr"):
        data["summary"][k].update(auroc=.99, by_class=dict(STTC=.1, HYP=.1))
        data["matched_grid"]["mean"][k] = dict(STTC=.99, HYP=.99)
        cases["groups"]["STTC_MI"]["mean_rate"][k] = .01
    cases["groups"]["STTC_MI"]["mean_rate"]["AOshift"] = .01
    decision = ao.gate(data, cases)
    assert decision["pass_fit"] and len(decision["checks"]) == 42


@pytest.mark.parametrize("name", ao.CONTROLS)
@pytest.mark.parametrize("metric", ("macro", "sttc_hyp", "fixed_sttc_hyp"))
def test_mechanisms_require_strict_macro_and_two_class_means(name, metric):
    data, cases = example()
    if metric == "macro":
        data["summary"][name]["auroc"] = data["summary"]["AO"]["auroc"]
    else:
        if metric == "sttc_hyp":
            table = {k: r["by_class"] for k, r in data["summary"].items()}
        else:
            table = data["matched_grid"]["mean"]
        # The mean can win while the separate AL HYP protection still vetoes AO.
        table["AO"].update(STTC=.875, HYP=.75)
        table[name].update(STTC=.625, HYP=.875)
        checks = ao.gate(data, cases)["checks"]
        expected = {"hyp_AL"} if metric == "sttc_hyp" and name == "AObase" else set()
        assert {k for k, ok in checks.items() if not ok} == expected
        table[name]["STTC"] = .75
    decision = ao.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"][metric + "_" + name]


@pytest.mark.parametrize("group,ref,equality", (
    ("MI_only", "AObase", True), ("MI_norm", "AObase", True), ("HYP_no_STTC", "AObase", True),
    ("MI_only", "T", False), ("MI_only", "AC", True), ("MI_norm", "AC", True),
    ("HYP_no_STTC", "AC", True), ("STTC_MI", "T", False), ("STTC_MI", "AC", False),
    ("STTC_MI", "AObase", False), ("STTC_MI", "AOoff", False)))
def test_group_equality_and_empty_support(group, ref, equality):
    data, cases = example()
    rates = cases["groups"][group]["mean_rate"]
    rates[ref] = rates["AO"]
    assert ao.gate(data, cases)["pass_fit"] is equality
    rates[ref] -= .000001
    assert not ao.gate(data, cases)["pass_fit"]
    rates[ref] = None
    assert not ao.gate(data, cases)["pass_fit"]


def test_no_sttc_hyp_guard_uses_its_own_unrounded_rate():
    from math import nextafter

    data, cases = example()
    data["summary"]["AO"]["by_class"]["HYP"] = .002
    rates = cases["groups"]["HYP_no_STTC"]["mean_rate"]
    assert rates["AO"] == rates["AC"] and ao.gate(data, cases)["pass_fit"]
    rates["AO"] = nextafter(rates["AC"], 1.)
    decision = ao.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, ok in decision["checks"].items() if not ok] == ["hyp_no_sttc_AC", "hyp_no_sttc_AL"]
    del cases["groups"]["HYP_no_STTC"]
    checks = ao.gate(data, cases)["checks"]
    assert not checks["support"] and not checks["hyp_no_sttc_AC"] and not checks["hyp_no_sttc_AL"]


@pytest.mark.parametrize("group", ("STTC_MI", "HYP_no_STTC", "MI_only", "MI_norm"))
@pytest.mark.parametrize("side", ("positive", "negative"))
def test_empty_fold_cannot_hide_behind_a_finite_mean(group, side):
    data, cases = example()
    part = cases["groups"][group]["folds"][3]
    part[side] = part["pairs"] = 0
    decision = ao.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"]["support"]


@pytest.mark.parametrize("label,ref,equality", (
    ("MI", "AObase", True), ("STTC", "AObase", False), ("HYP", "AObase", True),
    ("MI", "T", False), ("STTC", "T", False), ("MI", "AC", True),
    ("MI", "P", False), ("MI", "K", False), ("STTC", "AC", False), ("HYP", "AC", True)))
def test_class_protection_and_strict_gains(label, ref, equality):
    data, cases = example()
    table = data["summary"]
    table[ref]["by_class"][label] = table["AO"]["by_class"][label]
    assert ao.gate(data, cases)["pass_fit"] is equality
    table[ref]["by_class"][label] += .00001
    assert not ao.gate(data, cases)["pass_fit"]


def test_fold_counts_and_macro_thresholds():
    data, cases = example()
    s = data["summary"]["AO"]
    s["auroc"] = data["summary"]["AC"]["auroc"] + .0001
    s["by_class"]["CD"] = -.002
    for row in data["folds"]["AO"][:2]:
        row["macro"]["auroc"] = .935
    assert ao.gate(data, cases)["pass_fit"]
    s.update(delta=.000999, positive_folds=3, auroc=.935099)
    s["by_class"]["CD"] = -.00201
    data["folds"]["AO"][2]["macro"]["auroc"] = .935
    checks = ao.gate(data, cases)["checks"]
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
    old["AL"] = old["AObase"]
    grid["folds"]["AL"] = grid["folds"]["AObase"]
    old_grid = deepcopy(grid)
    monkeypatch.setattr(ao, "_read", lambda _: dict(folds=old, matched_grid=old_grid))
    arm = data["folds"]["AO"][0]
    arm["classes"]["STTC"] += .01
    ao._check(data)
    arm["classes"]["MI"] += .001
    with pytest.raises(ValueError, match="same selected grid"):
        ao._check(data)
    arm["chosen"] = [1., 10.]
    ao._check(data)
    grid["folds"]["AO"][0]["MI"] += .001
    with pytest.raises(ValueError, match="fixed-grid"):
        ao._check(data)
    grid["folds"]["AO"][0]["MI"] = .92
    data["folds"]["AObase"][2]["classes"]["STTC"] += .01
    with pytest.raises(ValueError, match="AObase"):
        ao._check(data)
    data["folds"]["AObase"][2]["classes"]["STTC"] = .85
    grid["folds"]["AObase"][1]["HYP"] += .01
    with pytest.raises(ValueError, match="fixed grid"):
        ao._check(data)
    grid["folds"]["AObase"][1]["HYP"] = .88
    data["folds"]["AOoff"][2]["classes"]["STTC"] += .001
    with pytest.raises(ValueError, match="AOoff"):
        ao._check(data)


def test_al_is_required_on_sttc_mi_but_shift_and_sort_are_not():
    data, cases = example()
    rates = cases["groups"]["STTC_MI"]["mean_rate"]
    rates["AOshift"] = rates["AOsort"] = .001
    assert ao.gate(data, cases)["pass_fit"]
    rates["AObase"] = rates["AO"]
    decision = ao.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, value in decision["checks"].items() if not value] == ["sttc_mi_AL", "sttc_mi_AObase"]


def test_all_stage_entrypoints_use_only_innovation_arms_and_outputs(monkeypatch):
    from scripts.next_hl import innovation_design as design, innovation_fit as fit

    calls = []
    monkeypatch.setattr(fit, "run", lambda replay=False: calls.append(("run", replay)))
    monkeypatch.setattr(ao, "score", lambda: calls.append("score"))
    monkeypatch.setattr(ao, "locked", lambda: calls.append("lock"))
    monkeypatch.setattr(ao, "publish", lambda name, data: calls.append(name))
    monkeypatch.setattr(design, "source", lambda name: name.encode())
    monkeypatch.setattr(ao.deploy, "_audit", lambda phase, sources: calls.append((phase, tuple(sources))))
    for stage in ("fit", "score", "replay", "deploy"):
        ao.main(stage)
    assert calls == [("run", False), "score", "lock", ("run", True), "innovation_replay",
                     "lock", ("innovation", ao.NAMES), "deploy_innovation"]
    with pytest.raises(ValueError, match="Unknown AO stage"):
        ao.main("dev")
    monkeypatch.setattr(design, "NAMES", ao.NAMES[::-1])
    with pytest.raises(ValueError, match="arm order"):
        ao.main("fit")


@pytest.mark.parametrize("ref,label", [("AC", "AC"), ("AObase", "AL")])
def test_macro_margin_and_fold_count_apply_to_each_winner_separately(ref, label):
    from math import nextafter

    data, cases = example()
    data["summary"][ref]["auroc"] = .9359
    # Step the candidate across the actual floating-point threshold. Adding
    # .0001 to the next representable reference can still round to .936.
    margin = data["summary"][ref]["auroc"] + .0001
    data["summary"]["AO"]["auroc"] = margin
    for row in data["folds"][ref][:2]:
        row["macro"]["auroc"] = .936
    assert ao.gate(data, cases)["pass_fit"]
    data["summary"]["AO"]["auroc"] = nextafter(margin, 0.)
    data["folds"][ref][2]["macro"]["auroc"] = .936
    checks = ao.gate(data, cases)["checks"]
    assert {k for k, value in checks.items() if not value} == {"macro_" + label, "folds_" + label}


def test_tiny_prediction_drift_cannot_hide_a_changed_pair_or_decision(monkeypatch):
    import numpy as np

    y = np.tile([[True], [False]], (5, 5))
    raw = np.zeros((2, 2, 5))
    prob = np.full_like(raw, .5)
    monkeypatch.setattr(ao.warp, "locked", lambda: {"AL": []})
    monkeypatch.setattr(ao.constraint_pairs, "index", lambda: (y, np.repeat(ao.FOLDS, 2)))
    monkeypatch.setattr(ao.constraint_pairs, "_load", lambda *args: (raw, prob))
    ao._same_scores({"AObase": []})
    raw[0, 0, 2] += 1e-14
    with pytest.raises(ValueError, match="same pairs"):
        ao._same_scores({"AObase": []})
    raw.fill(0.)
    prob[0, 1, 4] += 1e-14
    with pytest.raises(ValueError, match="held-out predictions"):
        ao._same_scores({"AObase": []})
