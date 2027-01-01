"""AA gate boundaries and strict six-cell comparisons."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.next_hl import subspace as aa
from scripts.next_hl.subspace_fit import _controls


def _example():
    names = (*aa.REFS, *aa.NAMES)
    groups = ("MI_only", "MI_norm", "STTC_MI", "MI_only_HYP_neg")
    rates = {g: {"mean_rate": {k: .12 if k == "AA" else .13 for k in names}} for g in groups}
    summary, folds, fixed = {}, {}, {}
    for k in names:
        level = .932 if k == "AA" else .93
        summary[k] = dict(auroc=level, delta=level-.93, positive_folds=5,
                          by_class={"MI": level-.93, "STTC": .0001, "HYP": -.002},
                          groups={g: dict(rate=rates[g]["mean_rate"][k]) for g in groups})
        folds[k] = [dict(macro=dict(auroc=level)) for _ in range(5)]
        fixed[k] = {"MI": level}
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=fixed)), dict(groups=rates)


def test_no_posthoc_control_or_hyp_claim():
    d, c = _example()
    assert aa.gate(d, c)["pass_fit"]
    c["groups"]["MI_only_HYP_neg"]["mean_rate"]["AA"] = .14
    d["summary"]["AAhalf"]["auroc"] = .95
    result = aa.gate(d, c)
    assert result["pass_fit"] and not result["hyp_negative_improved"]
    d["summary"]["AAmi0"]["by_class"]["MI"] = .01
    assert aa.gate(d, c)["pass_fit"]
    c["groups"]["MI_only"]["mean_rate"]["AAmi0"] = .12
    assert not aa.gate(d, c)["pass_fit"]


@pytest.mark.parametrize("name", aa.CONTROLS)
def test_selected_and_matched_mechanism_checks_are_strict(name):
    d, c = _example()
    for group, key in (("summary", "auroc"), ("summary", "by_class"), ("matched_grid", "MI")):
        test = deepcopy(d)
        rows = test[group] if group == "summary" else test[group]["mean"]
        rows[name][key] = rows["AA"][key]
        assert not aa.gate(test, c)["pass_fit"]


def test_missing_support_and_protection_boundaries():
    d, c = _example()
    s = d["summary"]["AA"]
    s["delta"], s["positive_folds"] = .001, 4
    d["folds"]["AA"][-2:] = d["folds"]["P"][-2:]
    for g in ("MI_only", "STTC_MI"):
        c["groups"][g]["mean_rate"]["P"] = .12
    assert aa.gate(d, c)["pass_fit"]
    for g in ("MI_only", "STTC_MI", "MI_norm"):
        for v in (None, .14):
            failed = deepcopy(c)
            failed["groups"][g]["mean_rate"]["AA"] = v
            assert not aa.gate(d, failed)["pass_fit"]
    c["groups"]["MI_norm"]["mean_rate"]["P"] = .12
    assert not aa.gate(d, c)["pass_fit"]


def test_controls_compare_all_cells_and_only_allowed_outputs():
    raw = np.ones((6, 3, 5))
    full = np.zeros_like(raw)
    pred = {k: raw.copy() for k in aa.NAMES}
    pred["AAoff"] = full.copy()
    pred["AAmi0"][:, :, 1] = 0
    pred["AA"][:, :, 1] = 2
    assert max(_controls(pred, raw, full).values()) == 0
    pred["AA"][-1, 1, 3] = 2
    with pytest.raises(ValueError):
        _controls(pred, raw, full)
