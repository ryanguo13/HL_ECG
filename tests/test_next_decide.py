from copy import deepcopy
import json

import pytest

from scripts.next_hl.decide import CLASSES, PUBLIC, decide, summarize, trigger


def fixture():
    groups = {k: {"rate": .12, "fp": 50}
              for k in ("HYP_CD", "HYP_no_STTC", "STTC_MI", "STTC_no_MI", "HYP_other", "MI_only", "CD_other")}
    base = dict(auroc=.93, groups=groups, fn_sttc=80)
    improved = dict(auroc=.931, delta=.001, positive_folds=4, by_class={c: .001 for c in CLASSES},
                    groups={g: dict(rate=.11, fp=51) for g in groups}, fn_sttc=78)
    return {k: deepcopy(base if k in ("T", "A0", "B0", "F") else improved)
            for k in ("T", "A0", "B0", "F", "A", "B", "C", "D", "E")}


@pytest.mark.parametrize("name", list("ABCDE"))
def test_no_tradeoff_against_hard_gates(name):
    s = fixture()
    assert decide(name, s)["pass_fit"]
    s[name]["positive_folds"] = 3
    assert not decide(name, s)["pass_fit"]
    s[name]["positive_folds"] = 5
    s[name]["by_class"]["HYP"] = -.00201
    assert not decide(name, s)["pass_fit"]
    s[name]["by_class"]["HYP"] = -.002
    s[name]["delta"] = .0009999
    assert not decide(name, s)["pass_fit"]


def test_mechanism_controls_and_empty_groups():
    s = fixture()
    s["A0"]["groups"]["HYP_CD"]["rate"] = .10
    s["B"]["groups"]["STTC_no_MI"]["fp"] = 52
    s["E"]["groups"]["HYP_other"]["rate"] = None
    s["C"]["by_class"]["MI"] = 0
    s["D"]["groups"]["CD_other"]["rate"] = None
    assert not any(decide(k, s)["pass_fit"] for k in "ABCDE")


def test_support_and_strict_residual():
    row = dict(groups={"MI_only": dict(positive=30, negative=30, rate=.10)}, classes={"MI": dict(rate=.09)})
    rows = [deepcopy(row) for _ in range(5)]
    rows[0]["groups"]["MI_only"]["positive"] = 29
    rows[1]["classes"]["MI"]["rate"] = .10
    assert trigger(rows, "C") == [2, 3, 4]


def test_published_gate_inputs_reproduce_all_first_round_decisions():
    d = json.loads((PUBLIC / "grouped_first.json").read_bytes())
    assert {name: summarize(r) for name, r in d["folds"].items()} == d["summary"]
    assert all(decide(k, d["summary"]) == d["decisions"][k] for k in "ABE")
    assert {k: trigger(d["folds"]["T"], k) for k in ("C", "D")} == d["residual_folds"]
