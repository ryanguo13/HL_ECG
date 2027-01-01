"""Registered AK conditions only, using synthetic summaries and folds."""

from copy import deepcopy

import pytest

from scripts.next_hl import scatter as ak


def example():
    names = ak.REFS + ak.NAMES
    summary, folds, same = {}, {}, {}
    for k in names:
        by = dict(MI=0., STTC=0., CD=0., HYP=0., NORM=0.)
        if k in ("AK", "AC", "AKoff"):
            by.update(MI=.001, HYP=.0005, STTC=.001 if k == "AK" else .0005)
        value = .936 if k == "AK" else .935
        summary[k] = dict(by_class=by, auroc=value, positive_folds=4, delta=.001)
        folds[k] = [dict(fold=i, macro=dict(auroc=value)) for i in ak.FOLDS]
        same[k] = dict(STTC=.875 if k == "AK" else .625, HYP=.875)
    groups = {g: dict(mean_rate={k: .12 for k in names},
                      folds=[dict(outer=i, positive=2, negative=3, pairs=6) for i in ak.FOLDS])
              for g in ("MI_only", "STTC_MI", "MI_norm", "HYP_no_STTC")}
    groups["MI_only"]["mean_rate"]["T"] = .13
    groups["STTC_MI"]["mean_rate"]["AK"] = .10
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=same)), dict(groups=groups)


def test_single_candidate_and_nonbinding_ablation_results():
    assert ak.REFS == ("T", "K", "P", "AC")
    assert ak.NAMES == ("AK", "AKshift", "AKdiag", "AKsame", "AKq", "AKr", "AKoff")
    assert ak.CONTROLS == ("AKshift", "AKdiag", "AKsame", "AKoff")
    assert ak.STTC_CONTROLS == ("AKsame", "AKoff")
    data, cases = example()
    for k in ("AKq", "AKr"):
        data["summary"][k].update(auroc=.99, by_class=dict(STTC=.1, HYP=.1))
        data["matched_grid"]["mean"][k] = dict(STTC=.99, HYP=.99)
        cases["groups"]["STTC_MI"]["mean_rate"][k] = .01
    cases["groups"]["STTC_MI"]["mean_rate"]["AKshift"] = .01
    decision = ak.gate(data, cases)
    assert decision["pass_fit"] and len(decision["checks"]) == 33


@pytest.mark.parametrize("name", ak.CONTROLS)
@pytest.mark.parametrize("metric", ("macro", "sttc_hyp", "fixed_sttc_hyp"))
def test_mechanisms_require_strict_macro_and_two_class_means(name, metric):
    data, cases = example()
    if metric == "macro":
        data["summary"][name]["auroc"] = data["summary"]["AK"]["auroc"]
    else:
        if metric == "sttc_hyp":
            table = {k: r["by_class"] for k, r in data["summary"].items()}
        else:
            table = data["matched_grid"]["mean"]
        # A higher competing HYP alone need not veto a higher AK arithmetic mean.
        table["AK"].update(STTC=.875, HYP=.75)
        table[name].update(STTC=.625, HYP=.875)
        assert ak.gate(data, cases)["pass_fit"]
        table[name]["STTC"] = .75
    decision = ak.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"][metric + "_" + name]


@pytest.mark.parametrize("group,ref,equality", (
    ("MI_only", "T", False), ("MI_only", "AC", True), ("MI_norm", "AC", True),
    ("HYP_no_STTC", "AC", True), ("STTC_MI", "T", False), ("STTC_MI", "AC", False),
    ("STTC_MI", "AKsame", False), ("STTC_MI", "AKoff", False)))
def test_group_equality_and_empty_support(group, ref, equality):
    data, cases = example()
    rates = cases["groups"][group]["mean_rate"]
    rates[ref] = rates["AK"]
    assert ak.gate(data, cases)["pass_fit"] is equality
    rates[ref] -= .000001
    assert not ak.gate(data, cases)["pass_fit"]
    rates[ref] = None
    assert not ak.gate(data, cases)["pass_fit"]


def test_no_sttc_hyp_guard_uses_its_own_unrounded_rate():
    from math import nextafter

    data, cases = example()
    data["summary"]["AK"]["by_class"]["HYP"] = .002
    rates = cases["groups"]["HYP_no_STTC"]["mean_rate"]
    assert rates["AK"] == rates["AC"] and ak.gate(data, cases)["pass_fit"]
    rates["AK"] = nextafter(rates["AC"], 1.)
    decision = ak.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, ok in decision["checks"].items() if not ok] == ["hyp_no_sttc_AC"]
    del cases["groups"]["HYP_no_STTC"]
    checks = ak.gate(data, cases)["checks"]
    assert not checks["support"] and not checks["hyp_no_sttc_AC"]


@pytest.mark.parametrize("group", ("STTC_MI", "HYP_no_STTC", "MI_only", "MI_norm"))
@pytest.mark.parametrize("side", ("positive", "negative"))
def test_empty_fold_cannot_hide_behind_a_finite_mean(group, side):
    data, cases = example()
    part = cases["groups"][group]["folds"][3]
    part[side] = part["pairs"] = 0
    decision = ak.gate(data, cases)
    assert not decision["pass_fit"] and not decision["checks"]["support"]


@pytest.mark.parametrize("label,ref,equality", (
    ("MI", "T", False), ("STTC", "T", False), ("MI", "AC", True),
    ("MI", "P", False), ("MI", "K", False), ("STTC", "AC", False), ("HYP", "AC", True)))
def test_class_protection_and_strict_gains(label, ref, equality):
    data, cases = example()
    table = data["summary"]
    table[ref]["by_class"][label] = table["AK"]["by_class"][label]
    assert ak.gate(data, cases)["pass_fit"] is equality
    table[ref]["by_class"][label] += .00001
    assert not ak.gate(data, cases)["pass_fit"]


def test_fold_counts_and_macro_thresholds():
    data, cases = example()
    s = data["summary"]["AK"]
    s["auroc"] = data["summary"]["AC"]["auroc"] + .0001
    s["by_class"]["CD"] = -.002
    for row in data["folds"]["AK"][:2]:
        row["macro"]["auroc"] = .935
    assert ak.gate(data, cases)["pass_fit"]
    s.update(delta=.000999, positive_folds=3, auroc=.935099)
    s["by_class"]["CD"] = -.00201
    data["folds"]["AK"][2]["macro"]["auroc"] = .935
    checks = ak.gate(data, cases)["checks"]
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
    old["AG"] = old["AKsame"]
    grid["folds"]["AG"] = grid["folds"]["AKsame"]
    old_grid = deepcopy(grid)
    monkeypatch.setattr(ak, "_read", lambda _: dict(folds=old, matched_grid=old_grid))
    arm = data["folds"]["AK"][0]
    arm["classes"]["STTC"] += .01
    ak._check(data)
    arm["classes"]["MI"] += .001
    with pytest.raises(ValueError, match="same selected grid"):
        ak._check(data)
    arm["chosen"] = [1., 10.]
    ak._check(data)
    grid["folds"]["AK"][0]["MI"] += .001
    with pytest.raises(ValueError, match="fixed-grid"):
        ak._check(data)
    grid["folds"]["AK"][0]["MI"] = .92
    data["folds"]["AKsame"][2]["classes"]["STTC"] += .01
    with pytest.raises(ValueError, match="AKsame"):
        ak._check(data)
    data["folds"]["AKsame"][2]["classes"]["STTC"] = .85
    grid["folds"]["AKsame"][1]["HYP"] += .01
    with pytest.raises(ValueError, match="fixed grid"):
        ak._check(data)
    grid["folds"]["AKsame"][1]["HYP"] = .88
    data["folds"]["AKoff"][2]["classes"]["STTC"] += .001
    with pytest.raises(ValueError, match="AKoff"):
        ak._check(data)


def test_same_phase_is_required_on_sttc_mi_but_shift_and_diag_are_not():
    data, cases = example()
    rates = cases["groups"]["STTC_MI"]["mean_rate"]
    rates["AKshift"] = rates["AKdiag"] = .001
    assert ak.gate(data, cases)["pass_fit"]
    rates["AKsame"] = rates["AK"]
    decision = ak.gate(data, cases)
    assert not decision["pass_fit"]
    assert [k for k, value in decision["checks"].items() if not value] == ["sttc_mi_AKsame"]


def test_all_stage_entrypoints_use_only_scatter_arms_and_outputs(monkeypatch):
    from scripts.next_hl import scatter_design as design, scatter_fit as fit

    calls = []
    monkeypatch.setattr(fit, "run", lambda replay=False: calls.append(("run", replay)))
    monkeypatch.setattr(ak, "score", lambda: calls.append("score"))
    monkeypatch.setattr(ak, "locked", lambda: calls.append("lock"))
    monkeypatch.setattr(ak, "publish", lambda name, data: calls.append(name))
    monkeypatch.setattr(design, "source", lambda name: name.encode())
    monkeypatch.setattr(ak.deploy, "_audit", lambda phase, sources: calls.append((phase, tuple(sources))))
    for stage in ("fit", "score", "replay", "deploy"):
        ak.main(stage)
    assert calls == [("run", False), "score", "lock", ("run", True), "scatter_replay",
                     "lock", ("scatter", ak.NAMES), "deploy_scatter"]
    with pytest.raises(ValueError, match="Unknown AK stage"):
        ak.main("dev")
    monkeypatch.setattr(design, "NAMES", ak.NAMES[::-1])
    with pytest.raises(ValueError, match="arm order"):
        ak.main("fit")
