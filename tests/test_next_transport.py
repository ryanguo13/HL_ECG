"""Registered AN conditions only, using synthetic summaries and folds."""

from copy import deepcopy

import pytest

from scripts.next_hl import transport as an


def example():
    names = an.REFS + an.NAMES
    summary, folds, same = {}, {}, {}
    for k in names:
        by = dict(MI=0., STTC=0., CD=0., HYP=0., NORM=0.)
        if k in ("AN", "AC", "ANbase", "ANoff"):
            by.update(MI=.001, HYP=.0005, STTC=.001 if k == "AN" else .0005)
        value = .936 if k == "AN" else .935
        summary[k] = dict(by_class=by, auroc=value, positive_folds=4, delta=.001)
        folds[k] = [dict(fold=i, macro=dict(auroc=value)) for i in an.FOLDS]
        same[k] = dict(STTC=.875 if k == "AN" else .625, HYP=.875)
    groups = {g: dict(mean_rate={k: .12 for k in names},
                      folds=[dict(outer=i, positive=2, negative=3, pairs=6) for i in an.FOLDS])
              for g in ("MI_only", "STTC_MI", "MI_norm", "HYP_no_STTC")}
    groups["MI_only"]["mean_rate"]["T"] = .13
    groups["STTC_MI"]["mean_rate"]["AN"] = .10
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=same)), dict(groups=groups)


def test_single_candidate_and_nonbinding_ablation_results():
    assert an.REFS == ("T", "K", "P", "AC")
    assert an.NAMES == ("AN", "ANturn", "ANflat", "ANbase", "ANq", "ANr", "ANoff")
    assert an.CONTROLS == ("ANturn", "ANflat", "ANbase", "ANoff")
    assert an.STTC_CONTROLS == ("ANbase", "ANoff")
    data, cases = example()
    for k in ("ANq", "ANr"):
        data["summary"][k].update(auroc=.99, by_class=dict(STTC=.1, HYP=.1))
        data["matched_grid"]["mean"][k] = dict(STTC=.99, HYP=.99)
        cases["groups"]["STTC_MI"]["mean_rate"][k] = .01
    cases["groups"]["STTC_MI"]["mean_rate"]["ANturn"] = .01
    decision = an.gate(data, cases)
    assert decision["pass_fit"] and len(decision["checks"]) == 42


@pytest.mark.parametrize("name", an.CONTROLS)
@pytest.mark.parametrize("metric", ("macro", "sttc_hyp", "fixed_sttc_hyp"))
def test_mechanisms_require_strict_macro_and_two_class_means(name, metric):
    data, cases = example()
    if metric == "macro":
        data["summary"][name]["auroc"] = data["summary"]["AN"]["auroc"]
    else:
        if metric == "sttc_hyp":
            table = {k: r["by_class"] for k, r in data["summary"].items()}
        else:
            table = data["matched_grid"]["mean"]
        # The mean can win while the separate AL HYP protection still vetoes AN.
        table["AN"].update(STTC=.875, HYP=.75)
        table[name].update(STTC=.625, HYP=.875)
        checks = an.gate(data, cases)["checks"]
        expected = {"hyp_AL"} if metric == "sttc_hyp" and name == "ANbase" else set()
        assert {k for k, ok in checks.items() if not ok} == expected
        table[name]["STTC"] = .75
    decision = an.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"][metric + "_" + name]


@pytest.mark.parametrize("group,ref,equality", (
    ("MI_only", "ANbase", True), ("MI_norm", "ANbase", True), ("HYP_no_STTC", "ANbase", True),
    ("MI_only", "T", False), ("MI_only", "AC", True), ("MI_norm", "AC", True),
    ("HYP_no_STTC", "AC", True), ("STTC_MI", "T", False), ("STTC_MI", "AC", False),
    ("STTC_MI", "ANbase", False), ("STTC_MI", "ANoff", False)))
def test_group_equality_and_empty_support(group, ref, equality):
    data, cases = example()
    rates = cases["groups"][group]["mean_rate"]
    rates[ref] = rates["AN"]
    assert an.gate(data, cases)["pass_fit"] is equality
    rates[ref] -= .000001
    assert not an.gate(data, cases)["pass_fit"]
    rates[ref] = None
    assert not an.gate(data, cases)["pass_fit"]


def test_no_sttc_hyp_guard_uses_its_own_unrounded_rate():
    from math import nextafter

    data, cases = example()
    data["summary"]["AN"]["by_class"]["HYP"] = .002
    rates = cases["groups"]["HYP_no_STTC"]["mean_rate"]
    assert rates["AN"] == rates["AC"] and an.gate(data, cases)["pass_fit"]
    rates["AN"] = nextafter(rates["AC"], 1.)
    decision = an.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, ok in decision["checks"].items() if not ok] == ["hyp_no_sttc_AC", "hyp_no_sttc_AL"]
    del cases["groups"]["HYP_no_STTC"]
    checks = an.gate(data, cases)["checks"]
    assert not checks["support"] and not checks["hyp_no_sttc_AC"] and not checks["hyp_no_sttc_AL"]


@pytest.mark.parametrize("group", ("STTC_MI", "HYP_no_STTC", "MI_only", "MI_norm"))
@pytest.mark.parametrize("side", ("positive", "negative"))
def test_empty_fold_cannot_hide_behind_a_finite_mean(group, side):
    data, cases = example()
    part = cases["groups"][group]["folds"][3]
    part[side] = part["pairs"] = 0
    decision = an.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"]["support"]


@pytest.mark.parametrize("label,ref,equality", (
    ("MI", "ANbase", True), ("STTC", "ANbase", False), ("HYP", "ANbase", True),
    ("MI", "T", False), ("STTC", "T", False), ("MI", "AC", True),
    ("MI", "P", False), ("MI", "K", False), ("STTC", "AC", False), ("HYP", "AC", True)))
def test_class_protection_and_strict_gains(label, ref, equality):
    data, cases = example()
    table = data["summary"]
    table[ref]["by_class"][label] = table["AN"]["by_class"][label]
    assert an.gate(data, cases)["pass_fit"] is equality
    table[ref]["by_class"][label] += .00001
    assert not an.gate(data, cases)["pass_fit"]


def test_fold_counts_and_macro_thresholds():
    data, cases = example()
    s = data["summary"]["AN"]
    s["auroc"] = data["summary"]["AC"]["auroc"] + .0001
    s["by_class"]["CD"] = -.002
    for row in data["folds"]["AN"][:2]:
        row["macro"]["auroc"] = .935
    assert an.gate(data, cases)["pass_fit"]
    s.update(delta=.000999, positive_folds=3, auroc=.935099)
    s["by_class"]["CD"] = -.00201
    data["folds"]["AN"][2]["macro"]["auroc"] = .935
    checks = an.gate(data, cases)["checks"]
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
    old["AL"] = old["ANbase"]
    grid["folds"]["AL"] = grid["folds"]["ANbase"]
    old_grid = deepcopy(grid)
    monkeypatch.setattr(an, "_read", lambda _: dict(folds=old, matched_grid=old_grid))
    arm = data["folds"]["AN"][0]
    arm["classes"]["STTC"] += .01
    an._check(data)
    arm["classes"]["MI"] += .001
    with pytest.raises(ValueError, match="same selected grid"):
        an._check(data)
    arm["chosen"] = [1., 10.]
    an._check(data)
    grid["folds"]["AN"][0]["MI"] += .001
    with pytest.raises(ValueError, match="fixed-grid"):
        an._check(data)
    grid["folds"]["AN"][0]["MI"] = .92
    data["folds"]["ANbase"][2]["classes"]["STTC"] += .01
    with pytest.raises(ValueError, match="ANbase"):
        an._check(data)
    data["folds"]["ANbase"][2]["classes"]["STTC"] = .85
    grid["folds"]["ANbase"][1]["HYP"] += .01
    with pytest.raises(ValueError, match="fixed grid"):
        an._check(data)
    grid["folds"]["ANbase"][1]["HYP"] = .88
    data["folds"]["ANoff"][2]["classes"]["STTC"] += .001
    with pytest.raises(ValueError, match="ANoff"):
        an._check(data)


def test_al_is_required_on_sttc_mi_but_turn_and_flat_are_not():
    data, cases = example()
    rates = cases["groups"]["STTC_MI"]["mean_rate"]
    rates["ANturn"] = rates["ANflat"] = .001
    assert an.gate(data, cases)["pass_fit"]
    rates["ANbase"] = rates["AN"]
    decision = an.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, value in decision["checks"].items() if not value] == ["sttc_mi_AL", "sttc_mi_ANbase"]


def test_all_stage_entrypoints_use_only_transport_arms_and_outputs(monkeypatch):
    from scripts.next_hl import transport_design as design, transport_fit as fit

    calls = []
    monkeypatch.setattr(fit, "run", lambda replay=False: calls.append(("run", replay)))
    monkeypatch.setattr(an, "score", lambda: calls.append("score"))
    monkeypatch.setattr(an, "locked", lambda: calls.append("lock"))
    monkeypatch.setattr(an, "publish", lambda name, data: calls.append(name))
    monkeypatch.setattr(design, "source", lambda name: name.encode())
    monkeypatch.setattr(an.deploy, "_audit", lambda phase, sources: calls.append((phase, tuple(sources))))
    for stage in ("fit", "score", "replay", "deploy"):
        an.main(stage)
    assert calls == [("run", False), "score", "lock", ("run", True), "transport_replay",
                     "lock", ("transport", an.NAMES), "deploy_transport"]
    with pytest.raises(ValueError, match="Unknown AN stage"):
        an.main("dev")
    monkeypatch.setattr(design, "NAMES", an.NAMES[::-1])
    with pytest.raises(ValueError, match="arm order"):
        an.main("fit")


@pytest.mark.parametrize("ref,label", [("AC", "AC"), ("ANbase", "AL")])
def test_macro_margin_and_fold_count_apply_to_each_winner_separately(ref, label):
    from math import nextafter

    data, cases = example()
    data["summary"][ref]["auroc"] = .9359
    # Step the candidate across the actual floating-point threshold. Adding
    # .0001 to the next representable reference can still round to .936.
    margin = data["summary"][ref]["auroc"] + .0001
    data["summary"]["AN"]["auroc"] = margin
    for row in data["folds"][ref][:2]:
        row["macro"]["auroc"] = .936
    assert an.gate(data, cases)["pass_fit"]
    data["summary"]["AN"]["auroc"] = nextafter(margin, 0.)
    data["folds"][ref][2]["macro"]["auroc"] = .936
    checks = an.gate(data, cases)["checks"]
    assert {k for k, value in checks.items() if not value} == {"macro_" + label, "folds_" + label}


def test_tiny_prediction_drift_cannot_hide_a_changed_pair_or_decision(monkeypatch):
    import numpy as np

    y = np.tile([[True], [False]], (5, 5))
    raw = np.zeros((2, 2, 5))
    prob = np.full_like(raw, .5)
    monkeypatch.setattr(an.warp, "locked", lambda: {"AL": []})
    monkeypatch.setattr(an.constraint_pairs, "index", lambda: (y, np.repeat(an.FOLDS, 2)))
    monkeypatch.setattr(an.constraint_pairs, "_load", lambda *args: (raw, prob))
    an._same_scores({"ANbase": []})
    raw[0, 0, 2] += 1e-14
    with pytest.raises(ValueError, match="same pairs"):
        an._same_scores({"ANbase": []})
    raw.fill(0.)
    prob[0, 1, 4] += 1e-14
    with pytest.raises(ValueError, match="held-out predictions"):
        an._same_scores({"ANbase": []})
