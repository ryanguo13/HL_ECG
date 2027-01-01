"""The registered V comparisons are conjunctive and controls cannot replace V."""

import pytest

from scripts.next_hl import enrichment as e


def trial():
    names = e.REFS + e.NAMES
    summary = {k: dict(auroc=.93, groups={g: {"rate": .11 if k == "T" else .10}
                                          for g in ("MI_only", "STTC_MI")},
                       by_class=dict(MI=.001, STTC=.001, CD=0., HYP=0., NORM=0.))
               for k in names}
    summary["V"].update(auroc=.9301, delta=.001, positive_folds=4)
    summary["V"]["by_class"].update(MI=.0011, NORM=-.002)
    folds = {k: [{"macro": {"auroc": .931 if k == "V" and i < 3 else .93}}
                 for i in range(5)] for k in names}
    fixed = {k: {"macro": .932 if k == "V" else .93} for k in names}
    return dict(summary=summary, folds=folds, matched_grid={"mean": fixed}), dict(
        mi_norm_rate={k: .049 if k == "V" else .05 for k in names})


def test_gate_boundaries_and_fixed_only_mechanism_set():
    data, cases = trial()
    data["matched_grid"]["mean"]["VnoR"]["macro"] = .99
    assert e.gate(data, cases)["pass_fit"]
    data["folds"]["V"][2]["macro"]["auroc"] = .93
    assert not e.gate(data, cases)["checks"]["folds_P"]


@pytest.mark.parametrize("name", e.NAMES[1:])
def test_each_control_must_lose(name):
    data, cases = trial()
    data["summary"][name]["auroc"] = .9301
    assert not e.gate(data, cases)["pass_fit"]
    if name not in ("VnoR", "VnoD"):
        data["summary"][name]["auroc"] = .93
        data["matched_grid"]["mean"][name]["macro"] = .932
        assert not e.gate(data, cases)["pass_fit"]


@pytest.mark.parametrize("rate", [.05, .06, None])
def test_mi_norm_cannot_tie_or_be_undefined(rate):
    data, cases = trial()
    cases["mi_norm_rate"]["V"] = rate
    assert not e.gate(data, cases)["pass_fit"]


def test_improvement_over_T_does_not_replace_P_or_K_tests():
    data, cases = trial()
    v = data["summary"]["V"]
    v["auroc"] = .93009
    v["by_class"]["MI"] = .001
    v["groups"]["STTC_MI"]["rate"] = .101
    v["groups"]["MI_only"]["rate"] = None
    g = e.gate(data, cases)
    assert not g["pass_fit"]
    assert all(not g["checks"][k] for k in ("macro_P", "mi_K", "mi_P", "STTC_MI_P", "MI_only_P"))


def test_no_dev_or_unknown_stage():
    with pytest.raises(ValueError, match="fit-only"):
        e.run("dev")
