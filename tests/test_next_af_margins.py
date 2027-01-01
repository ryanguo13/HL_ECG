"""Independent synthetic projections and public-only accounting checks for AF."""

from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import af_margins as audit
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("name", ("AC", "AF", "AFrrank", "AFdot", "AFwedge", "AFoff"))
def test_direct_projection_of_codes_matches_weight_projection_and_old_layout(name):
    rng = np.random.default_rng(937)
    t, f, z, h, x = (rng.normal(size=(5, n)) for n in (1895, 408, 408, 639, 1248))
    width = {"AC": 0, "AFoff": 0, "AFdot": 192, "AFwedge": 1056}.get(name, 1248)
    w = rng.normal(size=(4310+width, 2))
    w[2711:3671] = 0
    d, a = x[:, :192].reshape(5, 16, 12), x[:, 192:].reshape(5, 16, 66)
    if width in (0, 1056):
        d[:] = 0
    if width in (0, 192):
        a[:] = 0
    code = x[:, 192:] if name == "AFwedge" else x[:, :width]
    result = audit._parts(t, f, z, h, code, name, w)
    full = np.zeros((1248, 2))
    start = 192 if name == "AFwedge" else 0
    full[start:start+width] = w[3671:-639]
    m = np.broadcast_to(d.mean((1, 2), keepdims=True), d.shape)
    q = d.mean(2, keepdims=True)-m
    r = d.mean(1, keepdims=True)-m
    v = np.broadcast_to(a.mean(1, keepdims=True), a.shape)
    direct = np.stack([t @ w[:1895], f @ w[1895:2303], z @ w[2303:2711],
                       h[:, :351] @ w[-639:-288], h[:, 351:495] @ w[-288:-144], h[:, 495:] @ w[-144:],
                       *(k.reshape(5, 192) @ full[:192] for k in (m, q, r, d-m-q-r)),
                       *(k.reshape(5, 1056) @ full[192:] for k in (v, a-v))], axis=2)
    np.testing.assert_allclose(result, direct, rtol=0, atol=2e-12)
    w[3000, 0] = .01
    with pytest.raises(ValueError, match="MI-only"):
        audit._parts(t, f, z, h, code, name, w)


def test_projection_is_orthogonal_and_preserves_each_output():
    w = np.random.default_rng(401).normal(size=(1248, 2))
    proj = audit._phase(w)
    np.testing.assert_allclose(proj.sum(2), w, rtol=0, atol=1e-14)
    for x in proj.transpose(1, 0, 2):
        gram = x.T @ x
        np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-12)
    assert not proj[192:, :, :4].any() and not proj[:192, :, 4:].any()
    with pytest.raises(ValueError):
        audit._phase(w.T)
    w[0] = np.nan
    with pytest.raises(ValueError):
        audit._phase(w)


def test_af_only_flip_slots_keep_a_shared_tie_layer_and_old_cancellation():
    truth = np.array([True, False, False, False, False])
    # First pair: common AC/AE error, AF repairs it. Q ties, entering one layer of each slot.
    # Second: reverse. Third: AE ties, so AF is alone only on the half with AC also wrong.
    # Fourth: AE already fixed the AC error, so neither half qualifies.
    raw = dict(AC=np.array([0., 1., -1., 1., 1.]), AE=np.array([0., 1., -1., 0., -1.]),
               AF=np.array([0., -1., 1., -1., -1.]), AFqrank=np.array([0., 0., -1., 1., 1.]))
    parts = {k: np.zeros((5, 12)) for k in raw}
    parts["AF"][1:, 2] = [2, 3, 2, 0]
    for k in raw:
        parts[k][:, 7] = raw[k]-parts[k][:, 2]
    result = audit._flips(truth, raw, parts)
    assert result["with_q_fixed_vs_AC"]["n"] == .5
    row = result["without_q_fixed_vs_AC"]
    assert row["n"] == 1 and row["pos"] == 1 and row["neg"] == 2
    assert row["opposite"] == 1 and row["cancel"] == pytest.approx(1-2/6)
    assert row["new_only"] == 1 and row["gaps"][0] == -1 and row["gaps"][-1] == 1
    assert result["without_q_fixed_vs_AFqrank"]["gaps"][0] == -.5
    added = result["without_q_introduced_vs_AC"]
    assert added["n"] == 1 and not added["new_only"]
    assert not result["with_q_introduced_vs_AC"]["n"]


def _hits(truth, values):
    return ((np.sign(values[truth, None]-values[~truth])+1)/2).sum()


def test_rank_accounting_handles_intermediate_ties_and_distinct_crossed_heads():
    truth = np.array([True, True, False, False])
    start = np.array([-1., 1., 0., 1.])
    delta = np.zeros((4, 12))
    active = (2, 7, 9, 11)
    delta[:, active] = [[1, 0, 2, -1], [3, -1, -1, -1], [-2, 1, 1, 2], [1, -1, -1, 0]]
    end = start+delta.sum(1)
    cross = np.column_stack((end, 2*start))
    effects = audit._effects(truth, start, end, delta, cross)
    expected = np.zeros(12)
    for order in permutations(active):
        s = start.copy()
        for col in order:
            before = _hits(truth, s)
            s += delta[:, col]
            expected[col] += (_hits(truth, s)-before)/24
    np.testing.assert_allclose(effects["twelve"], expected, atol=1e-8)
    assert effects["fixed_input"] == [_hits(truth, end)-2, 0]
    raw = dict(AF=end, AFwedge=-end, AFdot=end, AFoff=start)
    row = audit._deletions(truth, raw, delta)
    d, w = delta[:, 6:10].sum(1), delta[:, 10:].sum(1)
    for name, scores in (("fixed", (end-d, end-w, end-d-w)), ("refit", (-end, end, start))):
        assert row[name] == [_hits(truth, end) - _hits(truth, s) for s in scores]
    assert row["fixed"] != row["refit"]


def test_public_flips_and_refits_match_eight_arm_histograms_on_each_fold():
    data, joint = _read("af_margins"), _read("alignment_overlap")
    assert data["split"] == "fit" and data["grid"] == [10, 10]
    assert data["terms"] == list(audit.TERMS) and set(data["groups"]) == set(audit.GROUPS)
    assert [c["outer"] for c in data["checks"]] == list(range(5))
    assert sum(c["n"] for c in data["checks"]) == data["n"] == 17072
    assert sum(c["missing_ac"] for c in data["checks"]) == 26
    assert sum(c["missing_i"] for c in data["checks"]) == 18
    assert all(max(c["errors"].values()) < audit.ATOL for c in data["checks"])
    for group, rows in data["groups"].items():
        for row, hist in zip(rows, joint["groups"][group]["rank2"], strict=True):
            mass = np.array(list(hist.values()))/2
            assert row["pairs"] == mass.sum()
            bits = {k: np.array([int(pattern[i]) for pattern in hist]) for i, k in enumerate(joint["arms"])}
            assert row["deletion"]["refit"] == [mass @ (bits[k]-bits["AF"])
                                                for k in ("AFwedge", "AFdot", "AC")]
            assert len(row["deletion"]["fixed"]) == 3
            assert 0 < row["w_refit_rms"] < 1
            for ref, entry in row["vs"].items():
                assert mass @ (bits[ref]-bits["AF"]) == entry["net"]
                for key, size in (("three", 3), ("twelve", 12)):
                    assert len(entry[key]) == size
                    assert sum(entry[key]) == pytest.approx(entry["net"], abs=1e-7)
                if ref != "AC":
                    assert len(entry["fixed_input"]) == 2
            only = (bits["AC"] == bits["AE"]) & (bits["AC"] != bits["AF"])
            assert len(row["flips"]) == 6
            for suffix, bad in (("fixed", 0), ("introduced", 1)):
                for label, q in (("with_q", bad), ("without_q", 1-bad)):
                    mask = only & (bits["AF"] == bad) & (bits["AFqrank"] == q)
                    for ref in (("AC",) if label == "with_q" else ("AC", "AFqrank")):
                        cell = row["flips"][f"{label}_{suffix}_vs_{ref}"]
                        assert cell["n"] == mass[mask].sum()
                        if cell["n"]:
                            assert 0 < max(cell["pos"], cell["neg"]) <= 2*cell["n"]
                            assert 0 <= cell["new_only"] <= cell["n"]
                            assert 0 <= cell["opposite"] <= 1 and 0 <= cell["cancel"] <= 1
                            assert len(cell["gaps"]) == 14
                            assert sum(cell["gaps"][:-1]) == pytest.approx(cell["gaps"][-1], abs=1e-9)
                            assert (cell["gaps"][0] <= 0 <= cell["gaps"][-1] if not bad else
                                    cell["gaps"][0] >= 0 >= cell["gaps"][-1])


def test_report_lines_from_public_counts_contributions_and_margins():
    lines = (PUBLIC / "af_margins.md").read_text(encoding="utf-8").splitlines()
    labels = dict(STTC="STTC", STTC_MI="伴 MI 的 STTC", HYP="HYP", HYP_no_STTC="无 STTC 的 HYP")

    def check(*values):
        assert "| " + " | ".join(values).replace("-", "−") + " |" in lines

    for k, rows in _read("af_margins")["groups"].items():
        label = labels[k]
        deletion = np.sum([r["deletion"]["fixed"] + r["deletion"]["refit"] for r in rows], axis=0)
        check(label, *(f"{x:+,.0f}" for x in deletion))
        first = rows[0]["vs"]["AC"]
        a = first["twelve"]
        check(label, *(f"{sum(v):+,.2f}" for v in (a[:6], a[6:10], a[10:])), f"{first['net']:+.0f}")
        if k in ("STTC", "HYP"):
            continue
        for ref in audit.REFS:
            v = np.mean([np.asarray(r["vs"][ref]["twelve"])*1e6/r["pairs"] for r in rows], axis=0)
            check(label, ref, *(f"{x:+,.2f}" for x in (v[:6].sum(), *v[6:], v.sum())))
            if ref != "AC":
                q = [r["vs"][ref] for r in rows]
                hits = np.sum([p["fixed_input"]+[p["net"]] for p in q], axis=0)
                check(label, ref, *(f"{x:+,.0f}" for x in hits))
        for prefix, q in (("with_q", "同翻"), ("without_q", "未翻")):
            for suffix, state in (("fixed", "修复"), ("introduced", "新错")):
                cells = [r["flips"][f"{prefix}_{suffix}_vs_AC"] for r in rows]
                n = [c["n"] for c in cells]
                v = np.average([c["gaps"] for c in cells], weights=n, axis=0)*1000
                opposite = np.average([c["opposite"] for c in cells], weights=n)
                check(label, q, state, f"{sum(n):,.0f}",
                      *(f"{x:+.2f}" for x in (v[0], v[1:7].sum(), v[10], v[12], v[-1])),
                      f"{opposite:.2%}", f"{sum(c['new_only'] for c in cells):,.0f}")
