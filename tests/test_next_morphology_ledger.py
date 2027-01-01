"""Reconcile synthetic M-shaped reports made only from public fit aggregates."""

from copy import deepcopy
import csv
from io import StringIO

import pytest

from scripts.next_hl import morphology_ledger as ledger, spatial_ledger


@pytest.fixture(scope="module")
def evidence():
    old, grouped = ledger._read("grouped_constraint"), ledger._read("grouped_spatial")
    pairs, deploy = ledger._read("spatial_pairs"), ledger._read("deploy_spatial")
    aliases = dict(T="T", K="K", M="Lwave", Mshift="Lfar", Mlow="Lprod", Mdrop="Lboth",
                   Mopen="K", Mpruned="Lboth")

    def rename(values, names=aliases):
        return {k: deepcopy(values[aliases[k]]) for k in names}

    for k in ("folds", "summary"):
        grouped[k] = rename(grouped[k])
    for k in ("folds", "mean"):
        grid = grouped["matched_grid"]
        grid[k] = rename(grid[k], ("K", *ledger.NAMES))
    grouped["matched_grid"].pop("closed_max_error")
    grouped["decisions"] = {"M": ledger.gate(grouped)}
    grouped["effects"] = ledger.effects(grouped)
    pairs["models"] = list(aliases)
    pairs["class_decisions"] = rename(pairs["class_decisions"])
    for group in pairs["groups"].values():
        for row in [*group["folds"], group["total"]]:
            row["arms"] = rename(row["arms"])
        group["mean_rate"] = rename(group["mean_rate"])
    deploy["phase"] = "morphology"
    deploy["arms"] = {k: deepcopy(deploy["arms"]["Lwave"]) for k in ledger.NAMES}
    replay = ledger._read("spatial_replay")
    replay.update(arms=6, outer_heads=30, training_partitions_checked=15, exact_HYP_constraints=True,
                  all_grid_max_abs_error=dict(Mopen_vs_K=0., non_HYP_vs_K=0., expansion=1e-14))
    return dict(grouped_constraint=old, grouped_morphology=grouped, morphology_pairs=pairs,
                deploy_morphology=deploy, morphology_replay=replay)


@pytest.fixture
def reports(evidence, monkeypatch):
    data = deepcopy(evidence)
    monkeypatch.setattr(ledger, "_read", data.__getitem__)
    return data


def test_public_spatial_ledger_unchanged():
    assert spatial_ledger.build().encode() == (ledger.PUBLIC / "spatial_lineage.csv").read_bytes()


def test_roles_k_contrasts_and_same_pair_reversals(reports):
    text = ledger.build()
    assert text == ledger.build() and "\r" not in text
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == ledger.NAMES
    assert [r["role"] for r in rows] == ["candidate", *["control"] * 4, "pruned"]
    assert [r["gate"] for r in rows] == ["stop", *["not_eligible"] * 5]
    summary = reports["grouped_morphology"]["summary"]
    for r in rows:
        name = r["arm"]
        s, base = summary[name], summary["K"]
        assert float(r["delta_vs_K"]) == pytest.approx(s["auroc"] - base["auroc"], abs=1e-10)
        delta_hyp = s["by_class"]["HYP"] - base["by_class"]["HYP"]
        assert float(r["hyp_delta_vs_K"]) == pytest.approx(delta_hyp, abs=1e-10)
        assert int(r["hyp_losses_vs_K"]) + int(r["hyp_both_wrong_vs_K"]) == int(r["hyp_fn"]) + int(r["hyp_fp"])
        for key in ledger.GROUPS:
            prefix = key.lower() + "_"
            old, new = (arm["groups"][key] for arm in (base, s))
            d = reports["morphology_pairs"]["groups"][key]["total"]["arms"][name]["vs"]["K"]
            assert float(r[prefix + "delta_rate_vs_K"]) == pytest.approx(new["rate"] - old["rate"], abs=1e-10)
            assert float(r[prefix + "retained_K_over_T"]) == d["retained_over_T"]
            lost = old["fixed"] - d["retained_over_T"]
            assert float(r[prefix + "lost_K_over_T"]) == lost <= d["introduced"]
            assert int(r[prefix + "fn_delta_vs_K"]) == new["fn"] - old["fn"]
        assert int(r["losses_vs_K"]) + int(r["both_wrong_vs_K"]) == int(r["fp"]) + int(r["fn"])
        fn, fp = (int(r[f"hyp_no_sttc_{field}_delta_vs_K"]) for field in ("fn", "fp"))
        assert r["hyp_no_sttc_threshold_relief"] == str(fn < 0 and fn + fp <= 0)
    assert float(rows[4]["delta_vs_K"]) == float(rows[4]["hyp_no_sttc_lost_K_over_T"]) == 0


def test_only_m_can_advance(reports, monkeypatch):
    decision = dict(checks={"synthetic": True}, pass_fit=True)
    monkeypatch.setattr(ledger, "gate", lambda _: decision)
    reports["grouped_morphology"]["decisions"]["M"] = decision
    rows = list(csv.DictReader(StringIO(ledger.build())))
    assert [r["arm"] for r in rows if r["gate"] == "advance"] == ["M"]


@pytest.mark.parametrize("source,path,value,match", [
    ("grouped_morphology", ("folds", "K", 0, "n"), 0, "references"),
    ("grouped_morphology", ("folds", "Mlow", 1, "chosen"), [7, 7], "selection"),
    ("grouped_morphology", ("folds", "Mshift", 2, "scores_sha256"), "bad", "digest"),
    ("grouped_morphology", ("summary", "M", "delta"), 0., "summary"),
    ("grouped_morphology", ("decisions", "M", "pass_fit"), True, "gate"),
    ("grouped_morphology", ("effects", "fixed", "HYP_CD"), 1., "effects"),
    ("grouped_morphology", ("matched_grid", "grid"), [1, 10], "fixed grid"),
    ("grouped_morphology", ("matched_grid", "folds", "K", 0, "HYP_CD"), .9, "selected scores"),
    ("grouped_morphology", ("matched_grid", "mean", "Mdrop", "HYP_no_STTC"), .9, "grid mean"),
    ("morphology_pairs", ("groups", "HYP_CD", "folds", 0, "arms", "M", "loss"), 0., "Pair counts"),
    ("morphology_pairs", ("groups", "HYP_no_STTC", "total", "arms", "Mpruned", "vs", "K",
                          "retained_over_T_fraction"), .001, "pair totals"),
    ("morphology_pairs", ("class_decisions", "M", "K", "HYP", "wins"), -1, "threshold"),
    ("morphology_replay", ("outer_heads",), 29, "replay"),
    ("morphology_replay", ("all_grid_max_abs_error", "expansion"), 2e-10, "all-grid"),
    ("morphology_replay", ("exact_HYP_constraints",), False, "all-grid"),
    ("deploy_morphology", ("arms", "Mshift", "inference_sha256"), "a" * 64, "sources"),
    ("deploy_morphology", ("arms", "Mpruned", "folds", 0, "reused_from"), "M", "timing reuse"),
])
def test_reject_changed_evidence(reports, source, path, value, match):
    target = reports[source]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        ledger.build()
