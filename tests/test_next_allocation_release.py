"""Reconstruct AP's public grouped-fit ledger and test its consistency checks."""

import csv
from hashlib import sha256
from io import StringIO
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import allocation_design, allocation_ledger as ledger
from scripts.next_hl.allocation import NAMES, gate
from scripts.next_hl.split import FOLDS, PUBLIC


def test_public_release_and_single_candidate():
    text = ledger.build()
    assert (PUBLIC / "allocation_lineage.csv").read_bytes() == text.encode("utf-8")
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == NAMES
    assert [r["arm"] for r in rows if r["role"] == "candidate"] == ["AP"]
    assert all(r["gate"] == "not_eligible" for r in rows[1:])
    assert [int(r["total_columns"]) for r in rows] == [4982, 4982, 4982, 4646, 4838, 4790, 4310]
    assert [r["arm"] for r in rows if r["mechanism_control"] == "True"] == [
        "APabs", "APsort", "APbase", "APoff"]
    assert [r["arm"] for r in rows if r["sttc_mi_control"] == "True"] == ["APbase", "APoff"]
    assert [r["arm"] for r in rows if r["role"] == "pruned"] == ["APbase", "APq", "APr", "APoff"]
    data, joint, history = map(ledger._read, ("grouped_allocation", "allocation_cases", "allocation_history"))
    decision = gate(data, joint)
    assert data["decisions"] == {"AP": decision} and len(decision["checks"]) == 42
    assert rows[0]["gate"] == ("advance" if decision["pass_fit"] else "stop")
    previous = ledger._read("grouped_warp")["folds"]
    for row in rows:
        arm = row["arm"]
        for ref in ("P", "AC", "AL"):
            delta = [a["macro"]["auroc"] - b["macro"]["auroc"]
                     for a, b in zip(data["folds"][arm], previous[ref], strict=True)]
            assert float(row["delta_vs_" + ref]) == pytest.approx(np.mean(delta), abs=5.1e-11, rel=0.)
            assert int(row["folds_up_vs_" + ref]) == sum(d > 0 for d in delta)
        same = data["matched_grid"]["mean"][arm]
        assert float(row["matched_10_10_sttc_hyp_auroc"]) == pytest.approx(
            (same["STTC"] + same["HYP"])/2, abs=5.1e-11, rel=0.)
        for g in ("STTC", "HYP", "STTC_MI", "HYP_no_STTC"):
            arms = joint["groups"][g]["total"]["arms"]
            comparisons = arms[arm]["vs"]
            for ref in ("P", "AC", "AL", "AP"):
                target = "APbase" if ref == "AL" else ref
                for key in ("fixed", "introduced"):
                    count = row[f"{g}_{key}_vs_{ref}"]
                    if arm == target:
                        assert count == ""
                    else:
                        assert float(count) == comparisons[target][key]
            for ref, base in (("AL", "APbase"), ("AC", "AC")):
                retained = row[f"{g}_retained_AP_over_{ref}"]
                if arm == "AP":
                    assert retained == ""
                    continue
                kept = 0 if arm == base else comparisons["AP"]["retained_over_" + base]
                assert float(retained) == kept
                lost = arms["AP"]["vs"][base]["fixed"] - kept
                assert 0 <= lost <= comparisons["AP"]["introduced"]
        for pool, field in product(("all", "norm"), ("lost", "recovered")):
            expected = sum(f[pool]["arms"][arm][field] for f in history["folds"])
            assert float(row[f"hyp_235_{pool}_AL_fresh_{field}"]) == expected


@pytest.fixture
def replay():
    folds = {"T": [dict(fold=i, n=3414 + int(i < 2)) for i in FOLDS]}
    controls = dict.fromkeys(ledger.CONTROL_ERRORS, 0.)
    errors = dict(ridge=0., scores=0., probability=0., mean=0.)
    rows = [dict(held=list(held), train=sum(r["n"] for r in folds["T"] if r["fold"] not in held),
                 missing=26, missing_i=18, controls=controls.copy(), max_error=errors.copy())
            for held in ledger.PARTS]
    result = dict(training_partitions_checked=15, partitions=rows, max_abs_error=errors,
                  all_grid_max_abs_error=controls)
    ledger._partitions(result, folds)
    return result, folds


@pytest.mark.parametrize("field", ["off_AC", "base_AL", "unchanged_outputs", "duplicate_scores",
                                   "duplicate_penalty", "ridge", "scores", "mean", "probability"])
def test_partition_rejects_exact_tolerance(replay, field):
    report, folds = replay
    row = report["partitions"][-1]
    key = "controls" if field in row["controls"] else "max_error"
    row[key][field] = 1e-7 if field == "ridge" else 2e-10
    with pytest.raises(ValueError, match="tolerance exceeded"):
        ledger._partitions(report, folds)


def test_missing_fold_control_fallback_and_stale_maximum(replay):
    report, folds = replay
    part = report["partitions"][0]
    part["missing_i"] += 1
    with pytest.raises(ValueError, match="I fallback"):
        ledger._partitions(report, folds)
    part["missing_i"] -= 1
    part["controls"]["base_AL"] = 1e-13
    with pytest.raises(ValueError, match="maximum"):
        ledger._partitions(report, folds)
    del part["controls"]["base_AL"]
    with pytest.raises(ValueError, match="training support or controls"):
        ledger._partitions(report, folds)
    report["partitions"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        ledger._partitions(report, folds)


def test_threshold_bytes_and_inference_are_checked_against_the_code():
    arms = {}
    for name in NAMES:
        source = allocation_design.source(name)
        row = dict(inference_bytes=len(source), thresholds_bytes=len(ledger._npy(np.full(5, .5))),
                   max_absolute_error=0.)
        arms[name] = dict(inference_sha256=sha256(source).hexdigest(), folds=[row]*5)
    ledger._sources(dict(arms=arms))
    arms["APbase"]["folds"][0]["thresholds_bytes"] += 1
    with pytest.raises(ValueError, match="inference"):
        ledger._sources(dict(arms=arms))


@pytest.mark.parametrize("key,ref", [("off_to_ap", "AC"), ("base_to_ap", "APbase")])
def test_independent_deletion_intersections_include_half_ties(key, ref):
    audit = ledger.cases
    states = np.array(list(product((-1., 0., 1.), repeat=4)))
    truth = np.arange(len(states)+1) < len(states)
    raw = np.zeros((len(audit.MODELS), len(truth)))
    for name, values in zip(("AP", "APbase", "AC", "APq"), states.T, strict=True):
        raw[audit.MODELS.index(name), :-1] = values
    raw[audit.MODELS.index("APoff")] = raw[audit.MODELS.index("AC")]
    row = audit._counts(audit._partition(truth, raw, np.full_like(raw, .5)))
    ledger._transitions(row)
    assert row[key]["fixed"]["APq"]["correct"] > 0
    row["arms"]["APq"]["vs"]["AP"]["retained_over_" + ref] += .5
    with pytest.raises(ValueError, match="same pairs over " + ref):
        ledger._transitions(row)


def test_hyp_history_checks_both_old_counts_and_the_new_stratum(monkeypatch):
    # Same historical net can hide different numbers of reversals.
    old, rows, strata = {}, [{} for _ in FOLDS], []
    for pool, cell, n, losses in (("all", "HYP_001_0", 3, [4, 20, 6, 43, 4]),
                                  ("norm", "HYP_001_norm", 2, [3, 18, 5, 20, 3])):
        old[cell] = dict(pairs=[47*n]*5, fixed=[1]*5, added=[v+1 for v in losses])
        for i, loss in enumerate(losses):
            arms = {name: dict(old_fixed=1, old_added=loss+1, lost=0, recovered=0,
                               fixed=0, added=0, shared=loss+2) for name in NAMES}
            arms["APoff"].update(lost=1, recovered=loss+1, fixed=loss+1, added=1, shared=1)
            arms["AP"].update(recovered=1, fixed=2, shared=loss)
            rows[i][pool] = dict(positive=47, negative=n, arms=arms)
            if pool == "all":
                strata.append(dict(positive=47, negative=n, vs=dict(
                    APbase=dict(fixed=2, introduced=0, shared=loss))))
    empty = dict(folds=[dict(positive=0, negative=3, vs=dict(
        APbase=dict(fixed=0, introduced=0, shared=0)))]*5)
    panels = {k: empty for k in ("00", "10", "11")}
    panels["01"] = dict(folds=strata, total=dict(positive=235))
    patterns = []
    joint = dict(hyp_no_sttc_by_positive=panels, groups=dict(HYP_no_STTC=dict(patterns=patterns)))
    module = ledger.allocation_history
    history = dict(folds=rows, by_support={}, by_support_all={}, by_support_other={})
    graph = [dict(support={}) for _ in FOLDS]
    for key in module.SUPPORT:
        parts = []
        for i, loss in enumerate([4, 20, 6, 43, 4]):
            pos, neg = (47 if key[0] == "1" else 0), (3 if key[1] == "1" else 0)
            graph[i]["support"][key] = dict(pos=pos, neg=neg, pairs=pos*neg)
            rank = [0]*8
            if pos*neg:
                rank[0], rank[5], rank[7] = 2*(pos*neg-loss-2), 4, 2*loss
                hist = {}
                for code, count in enumerate(rank):
                    bits = ["0"]*len(ledger.cases.MODELS)
                    for bit, arm in ((4, "APbase"), (2, "AP"), (1, "APq")):
                        bits[ledger.cases.MODELS.index(arm)] = str(int(bool(code & bit)))
                    hist["".join(bits)] = count
                patterns.append(dict(rank2=hist))
            parts.append(module._support_row(pos, neg, rank))
        history["by_support"][key] = history["by_support_all"][key] = module._support_summary(parts)
        history["by_support_other"][key] = module._support_summary([module._support_row(0, neg, [0]*8)]*5)
    reference = dict(audit=dict(groups=dict(HYP_235=graph)))
    monkeypatch.setattr(ledger, "_read", lambda name: reference if name == "an_graph" else old)
    monkeypatch.setattr(ledger.al_pairs, "summary", lambda prior, key, route: prior[key])
    ledger._history(history, joint)
    graph[0]["support"]["01"]["neg"] += 1
    with pytest.raises(ValueError, match="beat support"):
        ledger._history(history, joint)
    graph[0]["support"]["01"]["neg"] -= 1
    changed = rows[-1]["norm"]["arms"]["APabs"]
    changed.update(old_fixed=1.5, old_added=4.5)
    with pytest.raises(ValueError, match="historical pair counts"):
        ledger._history(history, joint)
    changed.update(old_fixed=1, old_added=4)
    strata[0]["vs"]["APbase"]["shared"] += .5
    with pytest.raises(ValueError, match="HYP strat"):
        ledger._history(history, joint)

def test_support_compares_previous_al_losses_and_both_endpoint_counts():
    from scripts.next_hl import ao_pairs

    # Four positives and four negatives. Each support quadrant contains
    # one positive in the historical CD pool and one in the other strata.
    audit = ledger.allocation_history
    history = {}
    for pool in audit.POOLS:
        p = 2 if pool == "by_support_all" else 1
        row = audit._support_row(p, 2, [2*p, 0, 0, 0, 0, 0, 0, 2*p])
        history[pool] = {key: audit._support_summary([row]*5) for key in audit.SUPPORT}
    p, n = np.zeros(16, int), np.zeros(16, int)
    p[[0, 1, 8, 9]], n[[0, 8]] = 1, 2
    code = int(np.flatnonzero(ao_pairs.AL)[0])
    slots = [ao_pairs.codec.WIDTH*(16*i+j)+k for i in np.flatnonzero(p)
             for j in np.flatnonzero(n) for k in (0, code)]
    panel = dict(positive=p, negative=n, rank2=[slots, [2]*len(slots)])
    prior = dict(folds=[dict(HYP=panel)]*5)
    ledger._ao_support(history, prior)
    p[8] += 1
    with pytest.raises(ValueError, match="AO history"):
        ledger._ao_support(history, prior)
    p[8] -= 1
    panel["rank2"][1][-2:] = [1, 3]
    with pytest.raises(ValueError, match="AO history"):
        ledger._ao_support(history, prior)
