"""Synthetic identities and aggregate-only checks for the AL margin replay."""

import numpy as np
import pytest

from scripts.next_hl import al_margins as audit
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("code", range(4))
def test_agreement_on_half_ties_and_opposing_old_changes(code):
    truth = np.array([True, False, False, False])
    start = np.array([0., 0., 1., -1.])
    end = np.array([1., 0., 1., 1.])
    delta = np.zeros((4, 8))
    delta[:, 1] = start-end
    delta[:, 7] = 2*(end-start)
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
        assert np.count_nonzero(r["input_sums"]) == code.bit_count()
    delta[0, 0] = 1
    with pytest.raises(AssertionError):
        audit._flips(truth, start, end, delta, direct)


def test_q_deletion_cd_cells_split_both_endpoints_and_only_one_head_changes():
    # Two positives with different MI and STTC. Each faces both types of CD negative.
    labels = np.array([[0, 0, 0, 1, 1], [0, 1, 1, 1, 1],
                       [0, 1, 0, 1, 0], [0, 0, 1, 1, 0]], dtype=bool)
    truth = labels[:, -1]
    end = np.array([0., 2., 1., 2.])
    q = np.array([-2., 2., 0., 0.])
    full = np.zeros((4, 8))
    full[:, 6] = q
    raw = dict(AL=end, ALr=np.array([3., 2., 1., 2.]), ALq=end, ALoff=end-q)
    d = audit._deletions(truth, raw, full, labels)
    r = d["ALr"]
    assert r["fixed"] == 0 and r["refit"] == -2
    assert r["both"] == [0, 1.5] and r["refit_only"] == [0, .5]
    assert r["by_cd"]["001"]["refit"] == [0, 1]
    assert r["by_cd"]["111"]["fixed"] == [.5, 0]
    assert d["ALq"]["fixed"] == d["ALq"]["refit"] == 0
    labels[0, 3] = False
    with pytest.raises(ValueError, match="HYP_CD"):
        audit._deletions(truth, raw, full, labels)


def test_r_only_head_keeps_the_r_slot_and_does_not_relabel_as_q():
    a = np.arange(3*144, dtype=float).reshape(3, 144)
    w = np.ones((144, 2))
    parts = audit._qr(a, w, audit.fit.solver.LAYOUT["ALr"])
    assert not parts[:, :, 0].any()
    np.testing.assert_array_equal(parts[:, :, 1], a @ w)
    assert not audit._qr(a[:, :0], w[:0], audit.fit.solver.LAYOUT["ALoff"]).any()


def test_public_folds_training_and_sharing():
    data = _read("al_margins")
    assert data["split"] == "fit" and data["grid"] == [10, 10] and data["n"] == 17072
    assert data["terms"] == list(audit.TERMS) and data["mixed_terms"] == list(audit.MIXED)
    assert [r["outer"] for r in data["partitions"]] == list(range(5))
    for k, n in (("held", 17072), ("missing_ac", 26), ("missing_i", 18)):
        assert sum(r[k] for r in data["partitions"]) == n
    for fold in data["partitions"]:
        assert fold["train"]+fold["held"] == data["n"]
        assert max(fold["errors"].values()) < audit.ATOL
        assert set(fold["sharing"]) == {b+"-"+a for b, a in audit.COMPARISONS}
        for r in fold["sharing"].values():
            assert r["normal"] < 1e-7 and r["energy_error"] < audit.ATOL
            np.testing.assert_allclose(np.sum(r["by_old"], 1), r["shared"], atol=1e-12, rtol=0)
            assert all(0 < v < 1 for v in r["shared"])


def _public_flips(public, k, i, before, after):
    if k in public["groups"]:
        part = public["groups"][k]["patterns"][i]
        hist, names = part["rank2"], public["models"]
    else:
        part = public["hyp_no_sttc_by_positive"][k[-2:]]["folds"][i]
        hist = {f"{j:03b}": n for j, n in enumerate(part["rank2"])}
        names = ["AC", "ALsame", "AL"]
        if before not in names or after not in names:
            return None
    a, b = names.index(before), names.index(after)
    return [sum(n for bits, n in hist.items() if bits[a] != bits[b] and bits[b] == v)/2
            for v in ("0", "1")]


def test_public_actual_changes_against_original_joint_ranks():
    data, public = _read("al_margins"), _read("warp_cases")
    assert tuple(data["groups"]) == audit.GROUPS
    for k, folds in data["groups"].items():
        assert len(folds) == 5
        for i, row in enumerate(folds):
            source = (public["groups"][k]["patterns"][i] if k in public["groups"] else
                      public["hyp_no_sttc_by_positive"][k[-2:]]["folds"][i])
            for key in ("positive", "negative"):
                assert row[key] == source[key]
            assert row["pairs"] == source["positive"]*source["negative"]
            for end, start in audit.COMPARISONS:
                r = row["comparisons"][end+"-"+start]
                counts = [r["flips"][key]["n"] for key in ("repair", "new")]
                expected = _public_flips(public, k, i, start, end)
                if expected is not None:
                    assert expected == counts
                assert counts[0]-counts[1] == r["net"]
                for field in ("contributions", "mixed"):
                    if field in r:
                        assert sum(r[field]) == pytest.approx(r["net"], abs=1e-7)
                for c in r["flips"].values():
                    assert 0 <= c["opposite"] <= c["n"]
                    assert len(c["sums"]) == 10
                    assert sum(c["sums"][:-1]) == pytest.approx(c["sums"][-1], abs=1e-9)
                    assert sum(c["absolute"][:2])+1e-10 >= c["absolute"][2]
                    if (end, start) in audit.SWAPS:
                        assert sum(c["agreement"]) == c["n"]
                        assert np.shape(c["input_sums"]) == (2, 2)
                        assert np.shape(r["fixed_input"]) == (3, 2)
            for arm in audit.DELETED:
                d = row["deletion"][arm]
                for mode in ("fixed", "refit"):
                    both = np.add(d["both"], d[mode+"_only"])
                    assert d[mode] == both[0]-both[1]
                    if mode == "refit":
                        counts = _public_flips(public, k, i, arm, "AL")
                        if counts is not None:
                            np.testing.assert_array_equal(both, counts)
                    if k == "HYP_CD" and arm == "ALr":
                        cells = list(d["by_cd"].values())
                        assert len(cells) == 8
                        assert sum(c["positive"]*c["negative"] for c in cells) == row["pairs"]
                        np.testing.assert_array_equal(np.sum([c[mode] for c in cells], 0), both)


def test_no_sttc_fixed_pool_reconstructs_each_whole_fold():
    data = _read("al_margins")["groups"]
    for i, full in enumerate(data["HYP_no_STTC"]):
        cells = [data["HYP_no_STTC_"+k][i] for k in ("00", "01", "10", "11")]
        assert all(c["negative"] == full["negative"] for c in cells)
        for key, r in full["comparisons"].items():
            parts = [c["comparisons"][key] for c in cells]
            for field in ("net", "contributions", "mixed", "fixed_input"):
                if field in r:
                    np.testing.assert_allclose(np.sum([p[field] for p in parts], 0), r[field],
                                               atol=5e-8, rtol=0)
            for direction, flip in r["flips"].items():
                for field in ("n", "opposite", "sums", "absolute", "input_sums", "agreement"):
                    if field in flip:
                        totals = np.sum([p["flips"][direction][field] for p in parts], 0)
                        np.testing.assert_allclose(totals, flip[field], atol=1e-9, rtol=0)


def test_report_tables():
    data = _read("al_margins")
    lines = (PUBLIC / "al_margins.md").read_text(encoding="utf-8").splitlines()

    def check(*cells):
        assert "| "+" | ".join(cells).replace("-", "−")+" |" in lines

    labels = ("STTC", "伴 MI 的 STTC", "HYP", "伴 CD 的 HYP", "无 STTC 的 HYP", "00", "01", "10", "11")
    for k, label in zip(audit.GROUPS, labels, strict=True):
        rows = data["groups"][k]
        d = [sum(r["deletion"][arm][mode] for r in rows)
             for mode in ("fixed", "refit") for arm in audit.DELETED]
        check(label, *(f"{v:+,.0f}" for v in d))
        values = np.mean([np.array(r["comparisons"]["AL-ALsame"]["mixed"])*1e6/r["pairs"]
                          for r in rows], axis=0)
        check(label, *(f"{v:+.2f}" for v in (*values, values.sum())))
        if k in ("STTC_MI", "HYP_no_STTC", "HYP_no_STTC_01"):
            for ref in audit.CONTROLS:
                changes = [r["comparisons"]["AL-"+ref] for r in rows]
                swap = np.sum([r["fixed_input"] for r in changes], 0).ravel()
                check(label, ref, *(f"{v:+,.0f}" for v in (*swap, sum(r["net"] for r in changes))))
            for mode, outcome in (("repair", "修复"), ("new", "新错")):
                x = [r["comparisons"]["AL-ALsame"]["flips"][mode] for r in rows]
                n = sum(r["n"] for r in x)
                gap = 1000*np.sum([r["sums"] for r in x], axis=0)/n
                check(label, outcome, f"{n:,.0f}",
                      *(f"{v:+.3f}" for v in (gap[0], gap[1:7].sum(), *gap[7:])),
                      *(f"{v:,.0f}" for v in np.sum([r["agreement"] for r in x], axis=0)))
    cells = [r["deletion"]["ALr"]["by_cd"] for r in data["groups"]["HYP_CD"]]
    for key in cells[0]:
        rows = [c[key] for c in cells]
        counts = [str(sum(r["positive"] for r in rows)),
                  f"{sum(r['positive']*r['negative'] for r in rows):,}"]
        for mode in ("fixed", "refit"):
            a, b = np.sum([r[mode] for r in rows], axis=0)
            counts.extend((f"{a:,.0f}", f"{b:,.0f}", f"{a-b:+,.0f}"))
        check(key, *counts)
    for ref in (*audit.CONTROLS, "AC"):
        rows = [r["sharing"]["AL-"+ref] for r in data["partitions"]]
        for j, label in enumerate(("STTC", "HYP")):
            shares = [np.mean([r["shared"][j] for r in rows]), *np.mean([r["by_old"][j] for r in rows], 0)]
            check(ref, label, *(f"{100*v:.2f}" for v in shares),
                  *(f"{np.mean([r[k][j] for r in rows]):.7f}" for k in ("rms", "residual_rms")))
