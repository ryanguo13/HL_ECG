"""Synthetic checks of the prospective O decision rule."""

from copy import deepcopy

import pytest

from scripts.next_hl import coherence as o


def _trial():
    def rows(auc):
        return [dict(macro={"auroc": auc}, classes={"MI": {"auroc": auc}},
                     groups={"MI_only": {"rate": 1-auc}}) for _ in range(5)]
    def item(auc):
        return dict(auroc=auc, delta=auc-.9, positive_folds=5,
                    by_class=dict(MI=auc-.9, STTC=.001, CD=0., HYP=-.002, NORM=.001),
                    groups={"MI_only": {"rate": 1-auc}, "STTC_MI": {"rate": 1-auc}})
    levels = dict(T=.9, K=.902, O=.903, Oshift=.901, Oenergy=.901, Oskip=.904, Ocommon=.904, Odiff=.901)
    return dict(summary={k: item(a) for k, a in levels.items()},
                folds={k: rows(a) for k, a in levels.items()},
                matched_grid={"mean": {k: dict(MI=a, MI_only=1-a) for k, a in levels.items()}})


def test_secondary_skip_and_pruning_are_not_selection_tests():
    data = _trial()
    assert o.gate(data)["pass_fit"]
    effects = o.effects(data)
    for mode in effects.values():
        assert not mode["adjacent"] and not mode["both_needed"]
    data["folds"]["O"][:2] = deepcopy(data["folds"]["K"][:2])
    assert o.gate(data)["checks"]["folds_K"]
    data["folds"]["O"][2] = data["folds"]["K"][2]
    assert not o.gate(data)["checks"]["folds_K"]


@pytest.mark.parametrize("name", ["K", "Oshift", "Oenergy"])
@pytest.mark.parametrize("metric", ["MI", "MI_only"])
def test_every_registered_mi_contrast_is_strict_and_requires_support(name, metric):
    data = _trial()
    means = data["matched_grid"]["mean"]
    means[name][metric] = means["O"][metric]
    result = o.gate(data)
    assert not result["checks"][f"fixed_{metric}_vs_{name}"]
    assert not result["pass_fit"]
    data = _trial()
    field, key = ("classes", "auroc") if metric == "MI" else ("groups", "rate")
    data["folds"][name][2][field][metric][key] = None
    result = o.gate(data)
    assert not result["checks"][f"selected_{metric}_vs_{name}"]
    assert not result["pass_fit"]


@pytest.mark.parametrize("field,value", [("delta", .0009999), ("positive_folds", 3), ("CD", -.00201),
                                         ("STTC", 0.), ("MI", 0.), ("STTC_MI", None), ("MI_only", .11)])
def test_reference_protections(field, value):
    data = _trial()
    arm = data["summary"]["O"]
    if field in arm["by_class"]:
        arm["by_class"][field] = value
    elif field in arm["groups"]:
        arm["groups"][field]["rate"] = value
    else:
        arm[field] = value
    assert not o.gate(data)["pass_fit"]


def test_no_held_out_development_command():
    with pytest.raises(ValueError, match="fit-only"):
        o.run("dev")
