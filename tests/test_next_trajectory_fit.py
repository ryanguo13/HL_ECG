import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_c.features import features as c
from policies.candidates.next_h.features import features as h
from scripts.next_hl import blocks, order, trajectory as study


def _summary(gain):
    return dict(auroc=.93 + gain, by_class={"MI": gain, "HYP": -.002}, positive_folds=4,
                delta=gain, groups={"MI_only": {"rate": .1 - gain}})


def test_candidate_specific_gates_and_missing_support():
    summary = {k: _summary(g) for k, g in zip(
        ("T", "C", "Hsort", "Hphase", "Habs", "Hloop"), (0, .0003, .0007, .001, .0011, .0012))}
    for arm, refs in study.CONTROLS.items():
        assert study.gate(summary, arm)["pass_fit"]
        for ref in refs:
            for field in ("auroc", "by_class", "groups"):
                alt = {**summary, ref: dict(summary[ref], **{field: summary[arm][field]})}
                assert not study.gate(alt, arm)["pass_fit"]
            alt = {**summary, ref: dict(summary[ref], groups={"MI_only": {"rate": None}})}
            assert not study.gate(alt, arm)["pass_fit"]
        for patch in (dict(delta=.00099), dict(positive_folds=3), dict(by_class={"MI": .01, "CD": -.00201})):
            alt = {**summary, arm: dict(summary[arm], **patch)}
            assert not study.gate(alt, arm)["pass_fit"]
    # Hsort is not a gate for Hloop.
    summary["Hsort"] = _summary(.002)
    assert study.gate(summary, "Hloop")["pass_fit"]
    assert not study.gate(summary, "Hphase")["pass_fit"]
    with pytest.raises(KeyError):
        study.gate(summary, "Hsort")
    with pytest.raises(ValueError, match="Reference arm"):
        order.fit_design(("C",), None)


def test_trajectory_packaging_and_column_integrity():
    x = np.zeros((2, 12, 5000))
    for r in range(200, 4800, 400):
        for lead in range(12):
            x[0, lead, r + lead:r + lead + 10] = -.4
            x[0, lead, r + lead + 12:r + lead + 19] = .9
    z = blocks.extract("H", x)
    original = np.stack([c(row)[0] for row in x])
    study.check_design(z, original)
    assert z["Habs"][:, 285:].max() > 0.
    for j, key in enumerate(study.NAMES):
        np.testing.assert_array_equal(z[key][:, 93:], np.stack([h(row)[j] for row in x]))
        with _modules(_compile("inference.py", blocks.inference(key))) as m:
            assert len(m.inference.FEATURE_NAMES) == 1895 + blocks.WIDTH[key]
            np.testing.assert_array_equal(m.inference.block_H(x[0])[j], z[key][0])
    for key, col, why in (("Hsort", 0, "prefix"), ("Hloop", 95, "Phase"), ("Habs", 300, "area")):
        wrong = {**z, key: z[key].copy()}
        wrong[key][1, col] = -5.
        with pytest.raises(ValueError, match=why):
            study.check_design(wrong, original)
