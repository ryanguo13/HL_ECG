from copy import deepcopy

import pytest

from scripts.next_hl import morphology as m


def _data():
    summary = {
        k: dict(auroc=.929, by_class=dict(HYP=.001, STTC=.001, MI=.001, NORM=0., CD=-.002),
                delta=.001, positive_folds=4,
                groups={g: dict(rate=.15, fn=3, fp=2) for g in m.c.GROUPS})
        for k in m.REFS + m.NAMES
    }
    summary["M"]["auroc"] = .930
    summary["M"]["by_class"]["HYP"] = .002
    for g in (m.GROUP, "MI_only", "STTC_MI"):
        summary["M"]["groups"][g]["rate"] = .14
    folds = {k: [dict(macro=dict(auroc=v)) for v in a] for k, a in
             (("M", [.92, .93, .94, .94, .94]), ("K", [.93] * 5))}
    return dict(summary=summary, folds=folds, matched_grid=dict(mean=m._measures(summary)))


def test_required_strict_gains_and_closed_stages():
    data = _data()
    assert m.gate(data)["pass_fit"]
    for path, value in [
            (("M", "positive_folds"), 3), (("M", "delta"), .0009999),
            (("M", "by_class", "CD"), -.002001), (("M", "by_class", "MI"), 0.),
            (("M", "by_class", "STTC"), 0.), (("M", "auroc"), .929),
            (("M", "groups", "MI_only", "rate"), .15),
            (("T", "groups", "STTC_MI", "rate"), None)]:
        changed = deepcopy(data)
        item = changed["summary"]
        for key in path[:-1]:
            item = item[key]
        item[path[-1]] = value
        assert not m.gate(changed)["pass_fit"]
    data["folds"]["M"][2]["macro"]["auroc"] = .93
    assert not m.gate(data)["pass_fit"]
    with pytest.raises(ValueError):
        m.run("dev")


@pytest.mark.parametrize("ref", m.CONTROLS)
def test_all_controls_in_both_comparisons(ref):
    for key in ("HYP", m.GROUP):
        data = _data()
        fixed = data["matched_grid"]["mean"]
        fixed[ref][key] = fixed["M"][key]
        assert not m.gate(data)["pass_fit"]
        data = _data()
        arm = data["summary"][ref]
        if key == "HYP":
            arm["by_class"][key] = .002
        else:
            arm["groups"][key]["rate"] = .14
        assert not m.gate(data)["pass_fit"]


def test_interaction_sign_and_threshold_condition():
    data = _data()
    assert m.effects(data)["selected"][m.GROUP] == pytest.approx(-.01)
    assert m.effects(data)["fixed"]["HYP"] == pytest.approx(-.001)
    assert not m.effects(data)["threshold_improved"]
    target = data["summary"]["M"]["groups"][m.GROUP]
    target.update(fn=2, fp=3)
    assert m.effects(data)["threshold_improved"]
    target.update(fp=4)
    assert not m.effects(data)["threshold_improved"]
    data["matched_grid"]["mean"]["Mlow"][m.GROUP] = None
    assert m.effects(data)["fixed"][m.GROUP] is None
    assert not m.gate(data)["pass_fit"]
