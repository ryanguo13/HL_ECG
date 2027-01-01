"""Cross-check public N evidence without the private fit cache."""

import json

import pytest

from scripts.next_hl import voltage, voltage_ledger
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC
from scripts.next_hl.trajectory_pairs import _sum_counts


def test_voltage_record_conservation_and_pruning():
    assert voltage_ledger.build().encode() == (PUBLIC / "voltage_lineage.csv").read_bytes()
    cases = _read("voltage_cases")
    pairs = _read("voltage_pairs")
    grouped = _read("grouped_voltage")
    assert cases["threshold_relief"]["N"] == grouped["effects"]["threshold_improved"]
    assert cases["models"] == pairs["models"]
    assert not any(f'"{k}":' in json.dumps(cases) for k in ("fit_index", "patient_id", "filename"))
    track = cases["tracked"]
    assert track["total"] == _sum_counts(track["folds"])
    for state, size in (("new_fn", 43), ("recovered_fn", 11)):
        counts = track["total"][state]
        for name in ("N", "NS", "NC"):
            assert counts[name]["tp"] + counts[name]["fn"] == counts["n"] == size
    for g in ("HYP_no_STTC", "HYP_CD"):
        extra, base = cases["groups"][g], pairs["groups"][g]
        assert extra["mean_rate"] == base["mean_rate"]
        for a, b in zip([*extra["folds"], extra["total"]], [*base["folds"], base["total"]], strict=True):
            for name in voltage.NAMES:
                for ref in ("K", "T"):
                    assert a["arms"][name]["vs"][ref] == b["arms"][name]["vs"][ref]
            full = a["arms"]["N"]
            for key in ("NS", "NC"):
                pruned = a["arms"][key]
                d = pruned["vs"]["N"]
                assert pruned["loss"] == full["loss"] - d["fixed"] + d["introduced"]
                assert d["retained_over_T"] <= min(full["vs"]["T"]["fixed"], pruned["vs"]["T"]["fixed"])
                assert d["losses"] + d["both_wrong"] == pruned["fn"] + pruned["fp"]


@pytest.mark.parametrize("arm", ["Nsort", "Nshift", "K"])
def test_strict_mechanism_gate(arm):
    data = _read("grouped_voltage")
    grid = data["matched_grid"]["mean"]
    grid["N"]["HYP"] = grid[arm]["HYP"]
    check = voltage.gate(data)
    assert not check["pass_fit"] and not check["checks"]["fixed_HYP_vs_" + arm]
    data["summary"]["N"]["groups"]["HYP_no_STTC"]["rate"] = None
    assert not voltage.gate(data)["checks"]["selected_HYP_no_STTC_vs_" + arm]
    assert voltage.effects(data)["selected"]["HYP_no_STTC"] is None
    with pytest.raises(ValueError):
        voltage.run("dev")
