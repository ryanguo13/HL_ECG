"""Synthetic AR case ledger checks, including an out-of-order AC reference bit."""

from itertools import product
import json

import numpy as np
import pytest

from scripts.next_hl import replicate_cases as audit, p_cells
from scripts.next_hl.metrics import compare


def test_six_arm_weak_orders_strict_thresholds_and_ac_repair_intersections():
    assert audit.MODELS == ("T", "K", "P", "AR", "ARwithin", "ARshift", "ARbase",
                            "ARq", "ARr", "AC", "ARoff")
    states = np.array(list(product((0., .5, 1.), repeat=6)))
    states = np.repeat(states, 1 + np.arange(len(states)) % 7, axis=0)
    m, n = len(audit.MODELS), len(states)
    loss = (np.arange(m*n).reshape(m, n) % 3) / 2
    anchors = ("T", "P", "AR", "ARbase", "AC", "ARoff")
    loss[[audit.MODELS.index(k) for k in anchors]] = states.T
    truth = np.arange(n + 1) < n
    raw = np.column_stack((.5 - loss, np.zeros(m)))
    prob = raw + .5
    prob[::2, -1] = .75
    wrong = (prob > .5) != truth
    row = audit._counts(audit._partition(truth, raw, prob))
    for i, name in enumerate(audit.MODELS):
        arm = row["arms"][name]
        assert arm["loss"] == loss[i].sum()
        assert arm["ties"] == (loss[i] == .5).sum()
        assert arm["fn"] == wrong[i, :-1].sum()
        assert arm["fp"] == int(i % 2 == 0)
        refs = set(audit.MODELS[:min(i, 4)])
        if name in audit.NAMES:
            refs.add("AC")
            if name != "ARbase":
                refs.add("ARbase")
        assert set(arm["vs"]) == refs
        for ref, result in arm["vs"].items():
            j = audit.MODELS.index(ref)
            assert result["fixed"] == (loss[j] - loss[i]).clip(min=0).sum()
            assert result["introduced"] == (loss[i] - loss[j]).clip(min=0).sum()
            assert result["shared"] == np.minimum(loss[i], loss[j]).sum()
            assert result["wins"] == (wrong[j] & ~wrong[i]).sum()
            assert result["losses"] == (~wrong[j] & wrong[i]).sum()
            assert result["both_wrong"] == (wrong[j] & wrong[i]).sum()
            if ref == "AC":
                assert "retained_over_P" in result
            if ref == "AR" and name in audit.NAMES:
                assert "retained_over_AC" in result
            for key, count in result.items():
                if key.startswith("retained_over_"):
                    h = audit.MODELS.index(key.removeprefix("retained_over_"))
                    assert count == (loss[h] - np.maximum(loss[i], loss[j])).clip(min=0).sum()
        for side, mask in (("correct", loss[i] <= .5), ("wrong", loss[i] > .5)):
            # Two common half-layers. A tied arm can both retain and lose half.
            correct_low = loss[i] == 0
            low = correct_low if side == "correct" else ~correct_low
            high_fixed = (loss[-1] > .5) & (loss[3] <= .5)
            low_fixed = (loss[-1] > 0) & (loss[3] == 0)
            expected = ((high_fixed & mask).sum() + (low_fixed & low).sum()) / 2
            assert row["off_to_ar"]["fixed"][name][side] == expected


def test_equal_fold_weight_and_missing_or_invalid_support():
    def make(y, x):
        raw = np.tile(x, (len(audit.MODELS), 1))
        return audit._partition(np.array(y, bool), raw, np.full(raw.shape, .5))

    good, bad = make([1, 0], [1, 0]), make([1, 0, 0], [0, 1, 1])
    panel = audit._summary([good] + [bad]*4)
    assert panel["total"]["pairs"] == 9
    assert panel["mean_rate"]["AC"] == .8
    assert audit._summary([bad]*4 + [make([1], [1])])["mean_rate"]["AR"] is None
    good["ties"][9] = 1
    with pytest.raises(ValueError, match="ties"):
        audit._counts(good)


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    labels = np.array(list(product((False, True), repeat=5))[1:])
    n, m = len(labels), len(audit.MODELS)
    raw = (np.arange(m*n*5).reshape(m, n, 5) * 11 % 17) / 16
    prob = raw.copy()
    h = audit.codec.HYP
    u, v = np.flatnonzero(labels[:, h] & ~labels[:, 2])[:2]
    prob[1, [u, v], h] = [.5, .75]
    prob[3, [u, v], h] = [.5, .75]
    prob[9, [u, v], h] = [.75, .5]
    raw[10], prob[10] = raw[9], prob[9]  # Full deletion reproduces the AC reference.
    j = prob[1].copy()
    j[[u, v], h] = [.75, .5]
    folds = {}
    for k, name in enumerate(audit.MODELS):
        fields = compare(labels, raw[0], prob[0], raw[k], prob[k])
        folds[name] = [dict(fold=i, **fields) for i in audit.FOLDS]
    folds = json.loads(json.dumps(folds))

    # Emulate the AC history with AC in slot 3 and an unrelated arm in slot 9.
    slots = [0, 1, 2, 9, 5, 6, 7, 8, 4, 3, 10]
    before = dict(models=list(audit.counts.cross_cases.MODELS), groups={}, tracked=dict(patterns=[]))
    for g, (target, mask) in audit._masks(labels).items():
        c = audit.CLASSES.index(target)
        pattern = audit._partition(labels[mask, c], raw[slots][:, mask, c], prob[slots][:, mask, c])
        before["groups"][g] = dict(patterns=[pattern]*5)
    history, cohorts = [], []
    for i in audit.FOLDS:
        old, prior, patterns = {}, {}, {}
        for key, at in (("new_fn", u), ("recovered_fn", v)):
            pos = int(i*n + at)
            hit = int(prob[2, at, h] > .5)
            old[key] = dict(fit_index=[pos], P_fn=[] if hit else [pos],
                            AC_fn=[] if prob[9, at, h] > .5 else [pos])
            prior[key] = dict(n=1, P=dict(tp=hit))
            patterns[key] = {"".join(str(int(x <= .5)) for x in prob[slots, at, h]): 1}
        history.append(dict(outer=i, tracked=old))
        cohorts.append(prior)
        before["tracked"]["patterns"].append(patterns)
    mi = p_cells._fold(p_cells._partition(labels, raw[[1, 0, 2, 2, 2, 2], :, 1]))
    cells = {"HYP": dict(negative=4), "STTC": dict(negative=3)}
    public = dict(grouped_cross=dict(folds={k: folds[k] for k in audit.REFS}), cross_cases=before,
                  p_cells=dict(summary=dict(folds=[mi]*5)), v_cells=dict(partitions=[cells]*5),
                  occupancy_cases=dict(tracked=dict(folds=cohorts)))
    # Earlier AL is in slot 3 in the prior release, ARbase is in slot 6 now.
    from scripts.next_hl import warp_cases
    al_slots = [0, 1, 2, 6, 4, 5, 3, 7, 8, 9, 10]
    previous = dict(models=list(warp_cases.MODELS), groups={}, tracked=dict(patterns=[]))
    for g, (target, mask) in audit._masks(labels).items():
        c = audit.CLASSES.index(target)
        pattern = audit._partition(labels[mask, c], raw[al_slots][:, mask, c], prob[al_slots][:, mask, c])
        previous["groups"][g] = dict(patterns=[pattern]*5)
    for i in audit.FOLDS:
        previous["tracked"]["patterns"].append({
            key: {"".join(str(int(x <= .5)) for x in prob[al_slots, at, h]): 1}
            for key, at in (("new_fn", u), ("recovered_fn", v))})
    prior_strata = warp_cases._strata(labels, raw[al_slots])
    previous["hyp_no_sttc_by_positive"] = {k: warp_cases._stratum_summary([v]*5)
                                             for k, v in prior_strata.items()}
    public["warp_cases"] = previous
    monkeypatch.setattr(audit, "PRIVATE", tmp_path)
    monkeypatch.setattr(audit, "_read", public.__getitem__)
    monkeypatch.setattr(audit.codec, "_read", public.__getitem__)
    monkeypatch.setattr(audit.codec, "COHORTS", {"new_fn": 5, "recovered_fn": 5})
    monkeypatch.setattr(audit, "index", lambda: (np.tile(labels, (5, 1)), np.repeat(audit.FOLDS, n)))
    monkeypatch.setattr(audit.constraint, "published", lambda: dict(folds={"J": []}))
    monkeypatch.setattr(audit, "_load", lambda *args: (np.concatenate((raw, j[None])),
                                                      np.concatenate((prob, j[None]))))
    (tmp_path / "cross_cases.json").write_text(json.dumps(history), encoding="utf-8")
    return folds, before, prob, u, v


def test_full_synthetic_audit_historical_intersections_and_private_changes(synthetic, tmp_path):
    folds, _, prob, u, v = synthetic
    cases = audit.audit(folds)
    assert audit.audit(folds) == cases
    audit.check_public(json.loads(json.dumps(cases)), folds)
    assert "fit_index" not in json.dumps(cases)
    assert all(k not in json.dumps(cases) for k in ("AB", "AD", "AO", "base_to_ao", "off_to_ao"))
    assert cases["groups"][audit.HYP_NEG]["total"]["pairs"] == 20
    assert cases["groups"][audit.OTHER_REST]["total"]["pairs"] == 210
    private = json.loads((tmp_path / "replicate_cases.json").read_bytes())
    assert all(k not in json.dumps(private) for k in ("AB", "AD", "AO"))
    assert private[0]["tracked"]["new_fn"]["AC_fn"] == []
    assert private[0]["tracked"]["new_fn"]["AR_fn"] == [u]
    assert set(private[0]["repairs"]["ARbase"]) == set(audit.BASES) - {"ARbase"}
    for key, at in (("new_fn", u), ("recovered_fn", v)):
        results = cases["tracked"]["total"][key]
        for i, name in enumerate(audit.MODELS[2:], 2):
            hit = prob[i, at, audit.codec.HYP] > .5
            for ref in ("P", "AR", "AC", "ARbase"):
                other = prob[audit.MODELS.index(ref), at, audit.codec.HYP] > .5
                assert results[name]["both_tp_with_" + ref] == 5 * (hit and other)
                assert results[name]["both_fn_with_" + ref] == 5 * (not hit and not other)
    for name, c in product(audit.NAMES, audit.CLASSES):
        vs = cases["groups"][c]["total"]["arms"][name]["vs"]["AC"]
        for field, metric in (("repairs", "wins"), ("regressions", "losses")):
            assert sum(len(ids) for p in private for ids in p[field][name]["AC"][c].values()) == vs[metric]
    for name, c in product(set(audit.NAMES) - {"ARbase"}, audit.CLASSES):
        vs = cases["groups"][c]["total"]["arms"][name]["vs"]["ARbase"]
        for field, metric in (("repairs", "wins"), ("regressions", "losses")):
            assert sum(len(ids) for p in private for ids in p[field][name]["ARbase"][c].values()) == vs[metric]
    path = tmp_path / "cross_cases.json"
    history = json.loads(path.read_bytes())
    history[0]["tracked"]["new_fn"]["AC_fn"] = [int(u)]
    path.write_text(json.dumps(history), encoding="utf-8")
    with pytest.raises(ValueError, match="AC HYP identities"):
        audit.audit(folds)


def test_reject_changed_ac_counts_cohorts_and_denominators(synthetic):
    folds, before, *_ = synthetic
    cases = audit.audit(folds)
    row = cases["groups"]["MI"]["total"]["arms"]["AR"]["vs"]["AC"]
    row["retained_over_P"] += .5
    with pytest.raises(ValueError, match="joint patterns"):
        audit.check_public(cases, folds)
    row["retained_over_P"] -= .5
    tracked = cases["tracked"]["total"]["new_fn"]["AR"]
    tracked["both_fn_with_AC"] += 1
    with pytest.raises(ValueError, match="cohort intersections"):
        audit.check_public(cases, folds)
    tracked["both_fn_with_AC"] -= 1
    pattern = before["groups"]["MI_norm"]["patterns"][0]
    pattern["negative"] += 1
    with pytest.raises(ValueError, match="reference errors or support"):
        audit._anchors(cases, before)
    pattern["negative"] -= 1
    pattern["ties"][3] += 1
    with pytest.raises(ValueError, match="reference errors or support"):
        audit._anchors(cases, before)
    pattern["ties"][3] -= 1
    before["tracked"]["patterns"][0]["new_fn"] = {"01011111111": 1}
    with pytest.raises(ValueError, match="J/K cohorts"):
        audit._anchors(cases, before)


def test_ac_projection_distinguishes_equal_marginals_with_different_joint_errors():
    old = {"00000000000": 2, "11111111111": 2}
    new = {"00000000010": 2, "11111111101": 2}
    assert audit.counts._projection(old, audit.counts.cross_cases.MODELS) != audit.counts._projection(new, audit.MODELS)
    assert audit.counts._projection(old, audit.counts.cross_cases.MODELS) == audit.counts._projection(new, audit.counts.cross_cases.MODELS)


def test_off_must_match_ac_on_the_same_examples(synthetic):
    folds, old, *_ = synthetic
    cases = audit.audit(folds)
    part = cases["groups"]["STTC_MI"]["patterns"][0]
    bits = next(iter(part["rank2"]))
    part["rank2"][bits[:-1] + str(1-int(bits[-1]))] = part["rank2"].pop(bits)
    with pytest.raises(ValueError, match="ARoff"):
        audit._anchors(cases, old)


def test_positive_only_strata_and_half_ties():
    y = np.array([[0, 0, 0, 1, 1], [0, 1, 0, 1, 1], [0, 1, 1, 1, 1],
                  [1, 0, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0]], bool)
    raw = np.zeros((len(audit.MODELS), len(y), 5))
    for k, v in zip(audit.SUBSET, ((-1, 0), (0, -1), (1, 0)), strict=True):
        raw[audit.MODELS.index(k), :2, audit.CLASSES.index("HYP")] = v
    cells = audit._strata(y, raw)
    assert [cells[k]["positive"] for k in audit.STRATA] == [0, 1, 0, 1]
    assert all(x["negative"] == 2 for x in cells.values())
    out = {k: audit._stratum_summary([v]*5) for k, v in cells.items()}
    assert out["01"]["mean_delta"] == {"AC": 1., "ARbase": .5}
    assert out["11"]["mean_delta"] == {"AC": 0., "ARbase": .5}
    assert out["11"]["total"]["vs"]["AC"]["shared"] == 5
    assert out["00"]["mean_delta"]["AC"] is None


def test_reject_changed_positive_strata(synthetic):
    folds = synthetic[0]
    cases = audit.audit(folds)
    cells = cases["hyp_no_sttc_by_positive"]
    cells["11"]["total"]["vs"]["ARbase"]["fixed"] += .5
    with pytest.raises(ValueError, match="stratum summary"):
        audit._check_strata(cases)
    cells["11"]["total"]["vs"]["ARbase"]["fixed"] -= .5
    part = cells["01"]["folds"][0]
    parts = [{k: part[k] for k in ("positive", "negative", "rank2")} for _ in audit.FOLDS]
    parts[0]["rank2"] = [2*part["pairs"]] + [0]*7
    cells["01"] = audit._stratum_summary(parts)
    with pytest.raises(ValueError, match="same pairs"):
        audit._check_strata(cases)


def test_ar_base_reproduces_previous_al_in_strata_and_pairs(synthetic):
    folds, *_ = synthetic
    cases = audit.audit(folds)
    previous = audit._read("warp_cases")
    part = previous["groups"]["MI_norm"]["patterns"][0]
    part["ties"][3] += 1
    with pytest.raises(ValueError, match="ARbase differs from AL"):
        audit.check_public(cases, folds)
    part["ties"][3] -= 1
    prior = previous["hyp_no_sttc_by_positive"]["01"]["folds"][0]
    prior["rank2"] = prior["rank2"][1:] + prior["rank2"][:1]
    with pytest.raises(ValueError, match="HYP strata"):
        audit.check_public(cases, folds)
