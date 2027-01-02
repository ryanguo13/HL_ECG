"""AN grouped-fit margin checks. Synthetic arrays and public aggregates only."""

import numpy as np
import pytest

from scripts.next_hl import an_margins as audit
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("name", (*audit.ARMS, *audit.DELETIONS))
def test_layout_and_forbidden_columns(name):
    layout = audit.fit.solver.LAYOUT[name]
    w = np.zeros((4310+len(layout), 2))
    w[3671:-639, 0] = layout+1
    scale = np.ones(3350)
    scale[-1] = .1
    w[-1, 1] = .5
    old, added = audit._weights(name, w, scale)
    assert old[3349, 1] == 5
    np.testing.assert_array_equal(old[3350:, 0], np.arange(1, 337))
    expected = np.zeros(336)
    expected[layout[336:]-336] = layout[336:]+1
    np.testing.assert_array_equal(added[:, 0], expected)
    w[2711, 1] = .01
    with pytest.raises(ValueError, match="MI-only"):
        audit._weights(name, w, scale)
    w[2711, 1], scale[-1] = 0., 0.
    with pytest.raises(ValueError, match="constant"):
        audit._weights(name, w, scale)


def test_unequal_perturbations_despite_matching_energy():
    x = {k: np.zeros((2, 672)) for k in audit.ARMS}
    for start in (336, 528):
        x["AN"][0, start:start+2] = [.2, -.2]
        x["ANturn"][0, start:start+2] = [-.2, .2]
        x["ANflat"][0, start:start+3] = [.2, 0, -.2]
    lengths, geometry = audit._geometry(x)
    np.testing.assert_allclose(lengths**2, [[.08, .08], [0., 0.]])
    for row in geometry.values():
        assert row["supported"] == 1
        assert row["ANturn"]["energy_cosine"] == pytest.approx(-1.)
        assert row["ANflat"]["energy_cosine"] == pytest.approx(.5)
    x["ANturn"][0, 336] = .2
    with pytest.raises(ValueError, match="identity"):
        audit._geometry(x)
    x["ANturn"][0, 336:338] = [-.1, .1]
    with pytest.raises(ValueError, match="identity"):
        audit._geometry(x)


def test_subtracting_a_block_and_refitting_can_move_in_opposite_directions():
    truth = np.array([True, False, False, False])
    a = np.array([0., 1., -1., 0.])
    fixed = np.array([0., -1., -1., -1.])
    end = np.array([0., 1., 1., 1.])
    row = audit._overlap(truth, a, fixed, end)
    assert row == dict(both=[0, 0], refit_only=[0, 1.5], fixed_only=[1.5, 0],
                       fixed=1.5, refit=-1.5)


def test_history_and_subtraction_share_the_same_tie_layers():
    truth = np.array([True, False, False])
    start = np.array([0., 0., 0.])
    fixed = np.array([0., -1., 1.])
    end = np.array([0., -1., -1.])
    # AL starts tied. Only the first half-repair is historical. The second
    # negative has AK disagreeing with the other two references.
    history = np.column_stack((end, end, fixed, start))
    row = audit._overlap(truth, start, fixed, end, history)
    assert row["historical"]["both"] == [.5, 0]
    assert row["historical"]["refit"] == row["outside"]["refit"] == .5
    assert row["outside"]["refit_only"] == [.5, 0]
    assert row["outside"]["fixed_only"] == [0, .5]
    assert row["fixed"] == 0 and row["refit"] == 1
    with pytest.raises(ValueError, match="historical"):
        audit._overlap(truth, start, fixed, end, history[:, :3])


def test_public_training_and_replay_checks():
    data = _read("an_margins")
    assert data["split"] == "fit" and data["grid"] == [10, 10] and data["n"] == 17072
    assert data["terms"] == list(audit.TERMS)
    assert [r["outer"] for r in data["partitions"]] == list(range(5))
    for row in data["geometry"].values():
        assert row["supported"] == 17033 and row["row_sum_error"] < audit.ATOL
        for arm in audit.ARMS[1:]:
            assert row[arm]["length_error"] < audit.ATOL
            assert 1-row[arm]["delta2"]/(2*row["energy"]) == pytest.approx(row[arm]["energy_cosine"])
    for k, n in (("held", 17072), ("missing_ac", 26), ("missing_i", 18)):
        assert sum(r[k] for r in data["partitions"]) == n
    for fold in data["partitions"]:
        assert fold["train"]+fold["held"] == data["n"]
        assert max(fold["errors"].values()) < audit.ATOL
        assert set(fold["sharing"]) == {b+"-"+a for b, a in audit.COMPARISONS}
        for key, row in fold["sharing"].items():
            assert ("with_kept" in row) == (key in ("ANq-AN", "ANr-AN"))
            for r, width in [(row, 8)] + ([(row["with_kept"], 9)] if "with_kept" in row else []):
                assert r["normal"] < 1e-7 and r["energy_error"] < audit.ATOL
                assert np.shape(r["by_old"]) == (2, width)
                np.testing.assert_allclose(np.sum(r["by_old"], 1), r["shared"], atol=1e-12, rtol=0)
                assert all(0 < v < 1 for v in r["shared"])
                np.testing.assert_allclose(r["residual_rms"], row["residual_rms"], atol=1e-12, rtol=0)


def _check_deletion(d):
    for mode in ("fixed", "refit"):
        both = np.add(d["both"], d[mode+"_only"])
        assert d[mode] == both[0]-both[1]
    if "historical" in d:
        for name in ("historical", "outside"):
            _check_deletion(d[name])
        for key in ("fixed", "refit", "both", "fixed_only", "refit_only"):
            np.testing.assert_array_equal(np.add(d["historical"][key], d["outside"][key]), d[key])


def test_public_counts_match_joint_ranks():
    data, public = _read("an_margins"), _read("transport_cases")
    assert tuple(data["groups"]) == audit.GROUPS
    for k, folds in data["groups"].items():
        assert len(folds) == 5
        for i, row in enumerate(folds):
            if k in public["groups"]:
                source = public["groups"][k]["patterns"][i]
                hist, names = source["rank2"], public["models"]
            else:
                source = public["hyp_no_sttc_by_positive"]["01"]["folds"][i]
                hist = {f"{j:03b}": n for j, n in enumerate(source["rank2"])}
                names = ["AC", "ANbase", "AN"]
            assert [row[k] for k in ("positive", "negative")] == [source["positive"], source["negative"]]
            assert row["pairs"] == row["positive"]*row["negative"]
            for end, start in audit.COMPARISONS:
                c = row["comparisons"][end+"-"+start]
                counts = [c["flips"][key]["n"] for key in ("repair", "new")]
                if start in names and end in names:
                    a, b = names.index(start), names.index(end)
                    assert counts == [sum(n for bits, n in hist.items() if bits[a] != bits[b]
                                          and bits[b] == v)/2 for v in ("0", "1")]
                assert counts[0]-counts[1] == c["net"]
                for field, size in (("contributions", 10), ("joint", 3)):
                    assert len(c[field]) == size
                    assert sum(c[field]) == pytest.approx(c["net"], abs=1e-7)
                for f in c["flips"].values():
                    assert 0 <= f["opposite"] <= f["n"]
                    assert len(f["sums"]) == 12
                    assert sum(f["sums"][:-1]) == pytest.approx(f["sums"][-1], abs=1e-9)
                    assert sum(f["absolute"][:2])+1e-10 >= f["absolute"][2]
                    if (end, start) in audit.SWAPS:
                        assert sum(f["agreement"]) == f["n"]
                        assert np.shape(f["input_sums"]) == (2, 2)
                        for field in ("fixed_input", "fixed_uniform"):
                            assert np.shape(c[field]) == (3, 2)
            for arm in audit.DELETIONS:
                d = row["deletion"][arm]
                _check_deletion(d)
                key = "AN-ANbase" if arm == "ANbase" else arm+"-AN"
                flips = row["comparisons"][key]["flips"]
                order = ["new", "repair"] if arm == "ANbase" else ["repair", "new"]
                np.testing.assert_array_equal(np.add(d["both"], d["refit_only"]), [flips[k]["n"] for k in order])


def test_public_strata_and_historical_subset():
    data, history, public = (_read(k) for k in ("an_margins", "transport_history", "transport_cases"))
    for i, rows in enumerate(data["delete_R_by_positive"]):
        all_hyp, cd = (data["groups"][g][i] for g in audit.GROUPS[1:])
        for key in audit.cases.STRATA:
            s = public["hyp_no_sttc_by_positive"][key]["folds"][i]
            assert [rows[key][k] for k in ("positive", "negative")] == [s["positive"], s["negative"]]
            _check_deletion(rows[key])
        for field in ("fixed", "refit", "both", "refit_only", "fixed_only"):
            np.testing.assert_array_equal(np.sum([rows[k][field] for k in audit.cases.STRATA], axis=0),
                                          all_hyp["deletion"]["ANq"][field])
        for name, value in cd["deletion"]["ANq"].items():
            assert rows["01"][name] == value
        for key, pool in (("01", "all"), ("01_norm", "norm")):
            _check_deletion(rows[key])
            ref = history["folds"][i][pool]["arms"]
            before, after = ref["AN"], ref["ANq"]
            assert rows[key]["full_vs_al"] == before["fixed"]-before["added"]
            assert rows[key]["q_vs_al"] == after["fixed"]-after["added"]
            assert rows[key]["historical"]["refit"] == (
                after["recovered"]-after["lost"]-before["recovered"]+before["lost"])


def test_report_tables():
    data = _read("an_margins")
    lines = (PUBLIC / "an_margins.md").read_text(encoding="utf-8").splitlines()

    def check(*values):
        assert "| "+" | ".join(values).replace("-", "−")+" |" in lines

    def counts(label, values):
        check(label, *(f"{v:+,.0f}" for v in values))

    def overlap(label, rows):
        totals = [np.sum([r[k] for r in rows], axis=0) for k in ("both", "fixed_only", "refit_only")]
        check(label, *(f"{p:,.0f} / {n:,.0f}" for p, n in totals),
              f"{sum(r['refit'] for r in rows):+,.0f}")

    labels = ("伴 MI 的 STTC", "无 STTC 的 HYP", "235 条")
    for g, label in zip(audit.GROUPS, labels, strict=True):
        rows = data["groups"][g]
        check(label, *(f"{sum(r[k] for r in rows):,}" for k in ("positive", "negative")),
              " / ".join(str(r["pairs"]) for r in rows), f"{sum(r['pairs'] for r in rows):,}")
        counts(label, [sum(r["deletion"][k][mode] for r in rows)
                       for mode in ("fixed", "refit") for k in audit.DELETIONS])
        overlap(label, [r["deletion"]["ANq"] for r in rows])
        changes = [r["comparisons"]["ANq-AN"] for r in rows]
        for key, direction in (("repair", "修复"), ("new", "新错")):
            flips = [r["flips"][key] for r in changes]
            n = sum(r["n"] for r in flips)
            gaps = np.sum([r["sums"] for r in flips], axis=0)*1000/n
            check(label, direction, f"{n:,.0f}",
                  *(f"{a:+.3f}" for a in (gaps[0], gaps[1:9].sum(), *gaps[-3:])),
                  f"{sum(r['opposite'] for r in flips):,.0f}")
        terms = np.mean([np.array(c["contributions"])*1e6/r["pairs"]
                         for r, c in zip(rows, changes, strict=True)], axis=0)
        check(label, *(f"{v:+,.2f}" for v in (*terms, terms.sum())))
        for end, start in audit.SWAPS:
            controls = [r["comparisons"][end+"-"+start] for r in rows]
            switches = list(np.sum([c["fixed_input"] for c in controls], axis=0))
            switches.append(np.sum([c["fixed_uniform"][2] for c in controls], axis=0))
            check(label, end, *(f"{a:+,.0f} / {b:+,.0f}" for a, b in switches),
                  f"{sum(c['net'] for c in controls):+,.0f}")

    strata = data["delete_R_by_positive"]
    for name, field in (("历史内", "historical"), ("历史外", "outside")):
        overlap("235 条"+name, [r["01"][field] for r in strata])
    overlap("235 条历史外，单标 NORM 阴性", [r["01_norm"]["outside"] for r in strata])
    for i, r in enumerate(strata):
        counts(str(i), [*(data["groups"][g][i]["deletion"]["ANq"]["refit"] for g in audit.GROUPS[:2]),
                        *(r["01"][k] for k in ("fixed", "refit", "full_vs_al", "q_vs_al"))])
    for key in audit.cases.STRATA:
        counts(key, [strata[4][key][k] for k in ("full_vs_al", "fixed", "refit", "q_vs_al")])
    sharing = [r["sharing"]["ANq-AN"]["with_kept"] for r in data["partitions"]]
    for j, target in enumerate(("STTC", "HYP")):
        terms = np.mean([[r["shared"][j], *r["by_old"][j]] for r in sharing], axis=0)
        check(target, *(f"{a:.2%}" for a in terms),
              *(f"{np.mean([r[k][j] for r in sharing]):.6f}" for k in ("rms", "residual_rms")))
