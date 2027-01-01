"""The P controls are ineligible even if their observed scores are higher."""

import numpy as np
import pytest

from scripts.next_hl import occupancy as p
from scripts.next_hl import occupancy_verify as verify


def _input():
    def summary(auc, loss):
        return dict(auroc=auc, delta=auc - .9, positive_folds=4,
                    by_class=dict(MI=.001, STTC=.002, CD=auc-.9, HYP=auc-.9, NORM=-.002),
                    groups={key: dict(rate=loss) for key in ("MI_only", "STTC_MI")})
    s = {k: summary(.902, .13) for k in p.REFS + p.NAMES}
    s.update(P=summary(.903, .12), T=summary(.9, .14))
    # Exact equivalents are outside the mechanism comparisons.
    s["Pwide"] = s["P"]
    return dict(summary=s, folds={k: [dict(macro=dict(auroc=r["auroc"])) for _ in range(5)]
                                  for k, r in s.items()},
                matched_grid=dict(mean={k: dict(macro=r["auroc"]) for k, r in s.items()}))


@pytest.mark.parametrize("mode", ["selected", "fixed"])
@pytest.mark.parametrize("arm", p.CONTROLS)
def test_seven_controls_must_each_lose_strictly_in_both_modes(mode, arm):
    data = _input()
    assert p.gate(data)["pass_fit"]
    if mode == "fixed":
        data["matched_grid"]["mean"][arm]["macro"] = .903
    else:
        data["summary"][arm]["auroc"] = .903
    decision = p.gate(data)
    assert not decision["pass_fit"] and not decision["checks"][mode + "_vs_" + arm]


def test_group_support_fold_and_class_guards():
    data = _input()
    arm = data["summary"]["P"]
    for key in ("MI_only", "STTC_MI"):
        for loss in (None, .13):
            arm["groups"][key]["rate"] = loss
            assert not p.gate(data)["pass_fit"]
        arm["groups"][key]["rate"] = .12
    arm["by_class"]["HYP"] = .0005
    assert not p.gate(data)["checks"]["cd_hyp_vs_K"]
    arm["by_class"]["HYP"] = .003
    for row in data["folds"]["P"][:2]:
        row["macro"]["auroc"] = .902
    assert p.gate(data)["pass_fit"]
    data["folds"]["P"][2]["macro"]["auroc"] = .902
    assert not p.gate(data)["pass_fit"]
    arm.update(positive_folds=3, delta=.00099)
    arm["by_class"].update(STTC=0., MI=0., NORM=-.0021)
    checks = p.gate(data)["checks"]
    assert not any(checks[k] for k in ("folds", "macro", "class_floor", "class_gain", "sttc_gain"))


def test_overlap_denominators_and_invalid_support():
    result = verify._support(np.array([0, 200, 400]), np.array([0, 100, 0]))
    assert result["fraction"] == pytest.approx(1/6)
    assert result["rate_p10_p50_p90"][1] == .25
    for ticks, overlap in ((0, 0), (40, 10), (201, 1), (200, 201), (200, -1)):
        with pytest.raises(ValueError):
            verify._support(np.array([ticks]), np.array([overlap]))


def test_direct_observations_preserve_mass_inner_products():
    rng = np.random.default_rng(43)
    d = dict(gmm_means=rng.normal(size=(24, 16)), gmm_vars=np.ones((24, 16)),
             gmm_priors=np.ones(24) / 24)
    data = [verify._direct(rng.normal(size=(980, 16)), rng.dirichlet(np.ones(24), size=980),
                           d, np.arange(780, 980)) for _ in range(3)]
    assert set(data[0]) == set(p.NAMES)
    small, wide = (np.stack([row[k] for row in data]) for k in ("P", "Pwide"))
    np.testing.assert_allclose(small @ small.T, wide @ wide.T, atol=1e-14)
    for row in data:
        np.testing.assert_array_equal(row["P"], np.r_[row["Pmass"], row["Pscatter"]])
        np.testing.assert_allclose(row["PfullS"], row["Pwhole"][24:])
        assert not np.allclose(row["Pshift"], row["P"])
        assert row["Pzero"].size == 0
