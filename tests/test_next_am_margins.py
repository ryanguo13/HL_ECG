"""AM margin identities and checks against released grouped-fit aggregates only."""

import numpy as np
import pytest

from scripts.next_hl import am_margins as audit
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


def test_training_lengths_keep_absent_blocks_zero_and_ignore_held_extremes():
    a = np.array([[0., 1.], [2., 3.], [4., 0.], [90., 80.]])
    mean, factors = audit._factors(a, np.arange(3))
    np.testing.assert_array_equal(mean, [3, 2])
    np.testing.assert_allclose(a*factors, [[0, 2], [3, 2], [3, 0], [3, 2]])
    with pytest.raises(ValueError, match="support"):
        audit._factors(a, [0])


def test_abs_changes_only_the_sign_of_timing():
    stats = np.zeros((2, 3, 2, 19))
    stats[0, 0, :, 7:9] = [-.25, .2]
    a = {k: np.zeros((2, 672)) for k in audit.ARMS}
    for j in (336, 528):
        a["AM"][0, j:j+2] = [.1, -.2]
        a["AMabs"][0, j:j+2] = [-.1, -.2]
        a["AMturn"][0, j:j+2] = [-.2, .1]
    lengths, by = audit._lengths(a, stats)
    np.testing.assert_allclose(lengths**2, [[.05, .05], [0, 0]])
    assert by["R"]["AMabs"]["energy_cosine"] == pytest.approx(.6)
    a["AMabs"][0, 529] *= -1
    with pytest.raises(ValueError, match="identity"):
        audit._lengths(a, stats)


@pytest.mark.parametrize("name", (*audit.ARMS, *audit.DELETIONS))
def test_both_al_blocks_and_the_retained_am_block_stay_in_place(name):
    layout = audit.fit.solver.LAYOUT[name]
    w = np.zeros((4310+len(layout), 2))
    w[3671:-639, 0] = layout+1
    scale = np.ones(3350)
    old, extra = audit._weights(name, w, scale)
    np.testing.assert_array_equal(old[3350:, 0], np.arange(1, 337))
    expected = np.zeros(336)
    expected[layout[336:]-336] = layout[336:]+1
    np.testing.assert_array_equal(extra[:, 0], expected)
    w[2711, 1] = .01
    with pytest.raises(ValueError, match="MI-only"):
        audit._weights(name, w, scale)


@pytest.mark.parametrize("code", range(4))
def test_agreement_and_opposing_al_term_on_half_ties(code):
    truth = np.array([True, False, False, False])
    start = np.array([0., 0., 1., -1.])
    end = np.array([1., 0., 1., 1.])
    delta = np.zeros((4, 10))
    delta[:, 7] = start-end
    delta[:, 9] = 2*(end-start)
    direct = np.zeros((4, 2, 2))
    if code & 2:
        direct[:, 0, 0] = end-start
    if code & 1:
        direct[:, 1, 1] = end-start
    rows = audit._flips(truth, start, end, delta, direct)
    for key, count in (("repair", 1), ("new", .5)):
        r = rows[key]
        assert r["n"] == r["opposite"] == count
        assert r["agreement"][code] == sum(r["agreement"]) == count
        assert sum(r["sums"][:-1]) == r["sums"][-1]
    delta[0, 0] = 1
    with pytest.raises(AssertionError):
        audit._flips(truth, start, end, delta, direct)


def test_deletion_is_not_equivalent_to_frozen_subtraction():
    truth = np.array([True, True, False, False])
    end = np.array([0., 2., 1., 2.])
    q = np.array([-2., 2., 0., 0.])
    full = np.zeros((4, 10))
    full[:, 8] = q
    full[:, 6] = 5*q
    raw = dict(AM=end, AMr=np.array([3., 2., 1., 2.]), AMq=end, AMbase=end-q)
    rows = audit._deletions(truth, raw, full)
    r = rows["AMr"]
    assert r["fixed"] == 0 and r["refit"] == -2
    assert r["both"] == [0, 1.5] and r["refit_only"] == [0, .5]
    assert rows["AMq"]["fixed"] == rows["AMq"]["refit"] == 0


def test_public_replay():
    data = _read("am_margins")
    assert data["split"] == "fit" and data["grid"] == [10, 10] and data["n"] == 17072
    assert data["terms"] == list(audit.TERMS) and data["mixed_terms"] == list(audit.MIXED)
    assert [r["outer"] for r in data["partitions"]] == list(range(5))
    for row in data["geometry"].values():
        assert row["supported"] == 17033 and max(row["sign_error"], row["length_error"]) < audit.ATOL
        for arm in audit.ARMS[1:]:
            assert 1-row[arm]["delta2"]/(2*row["energy"]) == pytest.approx(row[arm]["energy_cosine"])
    for k, n in (("held", 17072), ("missing_ac", 26), ("missing_i", 18)):
        assert sum(r[k] for r in data["partitions"]) == n
    for fold in data["partitions"]:
        assert fold["train"]+fold["held"] == data["n"]
        assert max(fold["errors"].values()) < audit.ATOL
        assert set(fold["sharing"]) == {b+"-"+a for b, a in audit.COMPARISONS}
        for r in fold["sharing"].values():
            assert r["normal"] < 1e-7 and r["energy_error"] < audit.ATOL
            assert np.shape(r["by_old"]) == (2, 8)
            np.testing.assert_allclose(np.sum(r["by_old"], 1), r["shared"], atol=1e-12, rtol=0)
            assert all(0 < v < 1 for v in r["shared"])


def test_public_actual_changes_against_joint_ranks():
    data, public = _read("am_margins"), _read("clock_cases")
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
                names = ["AC", "AMbase", "AM"]
            for key in ("positive", "negative"):
                assert row[key] == source[key]
            assert row["pairs"] == source["positive"]*source["negative"]
            for end, start in audit.COMPARISONS:
                r = row["comparisons"][end+"-"+start]
                counts = [r["flips"][key]["n"] for key in ("repair", "new")]
                if start in names and end in names:
                    a, b = names.index(start), names.index(end)
                    assert counts == [sum(n for bits, n in hist.items() if bits[a] != bits[b]
                                          and bits[b] == v)/2 for v in ("0", "1")]
                assert counts[0]-counts[1] == r["net"]
                for field, size in (("contributions", 10), ("mixed", 7), ("level", 5)):
                    if field in r:
                        assert len(r[field]) == size
                        assert sum(r[field]) == pytest.approx(r["net"], abs=1e-7)
                for c in r["flips"].values():
                    assert 0 <= c["opposite"] <= c["n"]
                    assert len(c["sums"]) == 12
                    assert sum(c["sums"][:-1]) == pytest.approx(c["sums"][-1], abs=1e-9)
                    assert sum(c["absolute"][:2])+1e-10 >= c["absolute"][2]
                    if (end, start) in audit.SWAPS:
                        assert sum(c["agreement"]) == c["n"]
                        assert np.shape(c["input_sums"]) == (2, 2)
                        for field in ("fixed_input", "fixed_flat"):
                            assert np.shape(r[field]) == (3, 2)
            for arm in audit.DELETIONS:
                d = row["deletion"][arm]
                for mode in ("fixed", "refit"):
                    both = np.add(d["both"], d[mode+"_only"])
                    assert d[mode] == both[0]-both[1]
                    if mode == "refit":
                        flips = row["comparisons"]["AM-"+arm]["flips"]
                        np.testing.assert_array_equal(both, [flips[k]["n"] for k in ("repair", "new")])
            assert row["deletion"]["AMbase"]["fixed"] == row["comparisons"]["AM-AMbase"]["fixed_added"]


def test_report_tables():
    data = _read("am_margins")
    lines = (PUBLIC / "am_margins.md").read_text(encoding="utf-8").splitlines()

    def check(*values):
        assert "| "+" | ".join(values).replace("-", "−")+" |" in lines

    for g, label in zip(audit.GROUPS, ("伴 MI 的 STTC", "无 STTC 的 HYP", "235 条"), strict=True):
        rows = data["groups"][g]
        check(label, *(f"{sum(r[k] for r in rows):,}" for k in ("positive", "negative")),
              " / ".join(str(r["pairs"]) for r in rows), f"{sum(r['pairs'] for r in rows):,}")
        values = [sum(r["deletion"][k][mode] for r in rows)
                  for mode in ("fixed", "refit") for k in audit.DELETIONS]
        check(label, *(f"{v:+,.0f}" for v in values))
        for name in ("AMabs", "AMturn"):
            changes = [r["comparisons"][name+"-AM"] for r in rows]
            switches = list(np.sum([c["fixed_input"] for c in changes], axis=0))
            switches.append(np.sum([c["fixed_flat"][2] for c in changes], axis=0))
            check(label, name, *(f"{a:+,.0f} / {b:+,.0f}" for a, b in switches),
                  f"{sum(c['net'] for c in changes):+,.0f}")
        records = [r["comparisons"]["AMabs-AM"] for r in rows]
        for key, direction in (("repair", "修复"), ("new", "新错")):
            flips = [r["flips"][key] for r in records]
            check(label, direction, f"{sum(r['n'] for r in flips):,.0f}",
                  *(f"{a:,.0f}" for a in np.sum([r["agreement"] for r in flips], axis=0)))
        terms = np.mean([np.array(c["contributions"])*1e6/r["pairs"]
                         for r, c in zip(rows, records, strict=True)], axis=0)
        check(label, *(f"{v:+,.2f}" for v in (*terms, terms.sum())))
    sharing = [r["sharing"]["AMabs-AM"] for r in data["partitions"]]
    for j, target in enumerate(("STTC", "HYP")):
        terms = np.mean([[r["shared"][j], *r["by_old"][j]] for r in sharing], axis=0)
        check("AMabs-AM", target, *(f"{a:.2%}" for a in terms),
              *(f"{np.mean([r[k][j] for r in sharing]):.6f}" for k in ("rms", "residual_rms")))
