"""V margin decomposition, half-tie accounting and independent public checks."""

import numpy as np
import pytest

from scripts.next_hl import v_margins as vm
from scripts.next_hl.split import PUBLIC


def test_raw_and_replaced_columns_close_independently():
    rng = np.random.default_rng(232)
    t, z, f, r, d = [rng.normal(size=(6, p)) for p in (1895, 639, 408, 24, 384)]
    codes = dict(Vfull=f, VnoD=np.column_stack((f, r)), VnoR=np.column_stack((f, d)),
                 V=np.column_stack((f, r, d)), Vraw=np.column_stack((f, rng.normal(size=f.shape))),
                 Vcat=rng.normal(size=(6, 816)))
    design = {k: np.column_stack((t, v, z)) for k, v in codes.items()}
    heads = {k: {"coef": rng.normal(size=(v.shape[1], 5))} for k, v in design.items()}
    scores = {k: v @ heads[k]["coef"] for k, v in design.items()}
    parts = vm._decompose(t, z, codes, heads)
    for arm, values in parts.items():
        np.testing.assert_allclose(values.sum(2), scores[arm] - scores["Vfull"], atol=1e-11)
    np.testing.assert_allclose(parts["V"][..., 3], r @ heads["V"]["coef"][2303:2327])
    np.testing.assert_allclose(parts["V"][..., 4], d @ heads["V"]["coef"][2327:2711])
    old, mass, scatter = vm._three("Vcat", np.moveaxis(parts["Vcat"], -1, 0))
    cat = codes["Vcat"]
    wc, wf = (heads[k]["coef"][1895:-639] for k in ("Vcat", "Vfull"))
    expected = cat[:, :24] @ wc[:24] + cat[:, 408:432] @ wc[408:432] - f[:, :24] @ wf[:24]
    np.testing.assert_allclose(mass, expected, atol=1e-12)
    np.testing.assert_allclose(mass + scatter, cat @ wc - f @ wf, atol=1e-12)
    np.testing.assert_allclose(old + mass + scatter, scores["Vcat"] - scores["Vfull"], atol=1e-11)
    codes["VnoR"][0, -1] += 1
    with pytest.raises(AssertionError):
        vm._decompose(t, z, codes, heads)


def test_aligned_half_layers_and_inclusive_near_boundary():
    # A single positive and six negatives. The last two sit just on
    # and just outside the near limit and stay correctly ordered.
    truth = np.arange(7) == 0
    raw = np.array([[0, 0, .1, 0, .1, -.02, -.0201],
                    [0, 0, .1, 0, .1, -.02, -.0201],
                    [0, .1, 0, 0, .1, -.02, -.0201],
                    [0, .1, 0, -.1, .1, -.02, -.0201],
                    [0, .1, -.1, .1, .1, -.02, -.0201],
                    [0, 0, .1, 0, .1, -.02, -.0201]])
    terms = {}
    for k in vm.COMPARED:
        values = terms[k] = np.zeros((7, len(vm.FIELDS[k])))
        values[:, -1] = raw[vm.MODELS.index(k)] - raw[0]
    table, ties = vm._bins(truth, raw, terms)
    order = vm.enrichment_cases.MODELS
    full = np.stack([raw[vm.MODELS.index(k)] if k in vm.MODELS else raw[0] for k in order])
    part = vm.enrichment_cases._partition(truth, full, np.full_like(full, .4))
    vm._check(table, ties, part, order, truth)
    rows = vm._margins(table, vm._cohorts(True))
    expected = dict(fixed=1, introduced=.5, shared=2, always_wrong=2,
                    near=3, near_correct=1.5, introduced_011=.5, fixed_011=.5, fixed_001=.5)
    for key, n in expected.items():
        assert rows[key]["n"] == n
    assert rows["introduced_001"]["mean"] is None
    assert rows["near"]["loss"] == [1, 1, 1.5, 1, 2, 1]
    np.testing.assert_allclose(rows["fixed"]["mean"][:6], [-.05, -.05, 0, .05, 0, -.05])
    with pytest.raises(AssertionError):
        vm._check(table, ties + 1, part, order, truth)
    with pytest.raises(AssertionError):
        vm._check(table[::-1], ties, part, order, truth)


def test_cancellation_is_pairwise_and_capped_by_smaller_change():
    x = np.array([[9, -5, -1, -9, 7], [-5, -2, 2, 1, 5], [0, 2, 0, 4, 2], [0, 0, 0, 2, -2]])
    np.testing.assert_array_equal(vm._stats("V", x)[:, -5:], [
        [1, 1, 3, 2, 2], [1, 0, 5, 6, 5], [0, 0, 2, 6, 0], [0, 0, 0, 0, 0]])


def _check_means(row):
    m = dict(zip(vm.STAT, row["mean"], strict=True))
    for arm in vm.COMPARED:
        total = sum(m[arm + "." + k] for k in vm.FIELDS[arm])
        assert m[arm] - m["Vfull"] == pytest.approx(total, abs=6e-9)
        assert 0 <= m[arm + ".old_larger_opposed"] <= m[arm + ".opposed"] <= 1
        assert 0 <= m[arm + ".cancelled"] <= min(m[arm + ".abs_new"], m[arm + ".abs_old"])


def test_published_margin_totals_and_folds_match_original_patterns():
    data = vm._read("v_margins")
    cases = vm._read("enrichment_cases")
    assert data["split"] == "fit" and data["records"] == 17072
    assert data["models"] == list(vm.MODELS) and data["fields"] == list(vm.STAT)
    assert data["folds"] == list(vm.FOLDS) and data["max_abs_replay_error"] < vm.ATOL
    assert data["near_limit"] == vm.LIMIT and set(data["groups"]) == set(vm.GROUPS)
    for key, group in data["groups"].items():
        rows = group["margins"]
        for row in rows.values():
            _check_means(row)
        for tag in group["folds"][0]:
            parts = [fold[tag] for fold in group["folds"]]
            assert rows[tag]["n"] == sum(p["n"] for p in parts)
            np.testing.assert_array_equal(rows[tag]["loss"], np.sum([p["loss"] for p in parts], 0))
            np.testing.assert_allclose(rows[tag]["mean"], np.average(
                [p["mean"] for p in parts], axis=0, weights=[p["n"] for p in parts]), rtol=0, atol=1.1e-9)
        for k, auc in group["auroc"].items():
            np.testing.assert_allclose(auc["mean"], np.mean(auc["folds"], 0), atol=1e-14, rtol=0)
            assert np.all(np.array(auc["low"]) <= np.array(auc["mean"]) + 1e-14)
            assert np.all(np.array(auc["high"]) >= np.array(auc["mean"]) - 1e-14)
        # Project by direct string indexing, separately from the numerical histogram.
        counts = {name: np.zeros(len(vm.MODELS) + 1) for name in rows if not name.startswith("near")}
        for i, pattern in enumerate(cases["groups"][key]["patterns"]):
            for k, auc in group["auroc"].items():
                ref = cases["groups"][key]["folds"][i]
                loss = ref["arms"]
                gain = (loss["Vfull"]["loss"] - loss[k]["loss"]) / ref["pairs"]
                assert sum(auc["folds"][i]) == pytest.approx(gain, abs=1e-14)
            for bits, n in pattern["rank2"].items():
                errors = [int(bits[cases["models"].index(a)]) for a in vm.MODELS]
                base, r, d, both = errors[:4]
                tags = []
                if base != both:
                    tags.append("fixed" if base else "introduced")
                    if key == "MI_only":
                        tags.append(f"{tags[0]}_{r ^ base}{d ^ base}1")
                elif base:
                    tags.append("shared")
                    if r and d:
                        tags.append("always_wrong")
                for tag in tags:
                    counts[tag] += n / 2 * np.array([1, *errors])
        for tag, values in counts.items():
            np.testing.assert_array_equal([rows[tag]["n"], *rows[tag]["loss"]], values)
    rows = data["groups"]["MI_only"]["margins"]
    for suffix, net in (("", 2760), ("_011", 1339), ("_001", 890)):
        assert rows["introduced" + suffix]["n"] - rows["fixed" + suffix]["n"] == net


def test_near_hyp_strata_recompose_each_fold_and_pooled_margins():
    group = vm._read("v_margins")["groups"]["MI_only"]
    by_hyp = group["near_negative"]
    for i, reference in enumerate([*group["folds"], group["margins"]]):
        rows = [by_hyp[tag] for tag in ("with_HYP", "without_HYP")]
        a, b = [r["folds"][i] if i < 5 else r["pooled"] for r in rows]
        row = reference["near"]
        assert a[0] + b[0] == row["n"]
        for j, k in ((1, "V"), (6, "Vraw")):
            assert a[j] + b[j] == row["loss"][vm.MODELS.index(k)] - row["loss"][0]
            pooled = np.average([a[j+1:j+5], b[j+1:j+5]], axis=0, weights=[a[0], b[0]])
            p = vm.STAT.index(k + ".T")
            expected = row["mean"][p:p+3] + [sum(row["mean"][p+3:p+5])]
            np.testing.assert_allclose(pooled, expected, rtol=0, atol=2e-9)


def test_displayed_tables_follow_unrounded_sums():
    groups = vm._read("v_margins")["groups"]
    mi = groups["MI_only"]
    text = (PUBLIC / "v_margins.md").read_text(encoding="utf-8").replace("−", "-")
    rows = [[v.strip() for v in line.strip("|").split("|")] for line in text.splitlines()
            if line.startswith("| ") and not line.startswith("| ---") and ("| +" in line or "| -" in line)]
    tags = ("fixed", "introduced", "fixed_011", "introduced_011", "fixed_001", "introduced_001",
            "always_wrong", "near_correct")
    for tag, values in zip(tags, rows[:8], strict=True):
        row = mi["margins"][tag]
        assert values[1] == f"{row['n']:,.0f}"
        assert values[2:] == [f"{row['mean'][j]:+.5f}" for j in (0, 6, 8, 7, 9, 10, 3)]
    for j, values in enumerate(rows[8:12]):
        sub = mi["near_negative"]["with_HYP" if j < 2 else "without_HYP"]
        offset = 1 if j % 2 == 0 else 6
        n, t, i, f, new = sub["pooled"][offset:offset+5]
        assert values[1] == f"{sub['pooled'][0]:,.0f}"
        assert values[3:8] == [f"{v:+.6f}" for v in (new, t, f, i, t + i + f + new)]
        assert values[8] == "、".join(str(int(r[offset])) for r in sub["folds"])
        assert int(values[9]) == n
    order = [("MI_only", k) for k in vm.COMPARED]
    order.extend((g, "V") for g in ("MI", "MI_norm", "STTC_MI", "HYP_no_STTC"))
    for (g, k), values in zip(order, rows[12:], strict=True):
        mean = groups[g]["auroc"][k]["mean"]
        assert values[1:] == [f"{v*1e6:+.1f}" for v in (*mean, sum(mean))]
