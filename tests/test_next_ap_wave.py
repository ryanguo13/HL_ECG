"""AP voltage replay, independent split geometry and public fit comparison panels."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from scripts.next_hl import ap_wave as w, ap_wave_pairs as pairs


def _read(name):
    return json.loads(Path(f"arena/next/{name}.json").read_bytes())


def test_path_accounts_for_both_extremes_and_origins():
    # Monotone, single peak, valley then peak, and repeated small turns.
    v = np.array([[3, 4, 5, 6, 7], [3, 5, 7, 5, 3], [3, 1, 4, 7, 5], [3, 5, 3, 5, 3]]).T
    net, span, total, extra = w._path(np.diff(v, axis=0))
    np.testing.assert_array_equal(net, v[-1]-v[0])
    np.testing.assert_array_equal(span, [4, 4, 6, 2])
    np.testing.assert_array_equal(total, [4, 8, 10, 8])
    np.testing.assert_array_equal(extra, [0, 0, 0, 4])
    np.testing.assert_allclose(w._path(-np.diff(v, axis=0)), [-net, span, total, extra])
    np.testing.assert_allclose(w._path(np.diff(v[::-1], axis=0)), [-net, span, total, extra])


def test_compression_changes_a_net_polarity_without_changing_step_signs():
    d = np.tile([.2, -.06, -.06], (6, 1)).T
    v = np.cumsum(np.vstack((np.zeros(6), d)), axis=0)
    clipped = .02*np.tanh(d/.02)
    np.testing.assert_array_equal(np.sign(d), np.sign(clipped))
    assert w._trajectory(d, v)[7] == pytest.approx(1.)
    assert w._trajectory(clipped, v)[7] == pytest.approx(-1.)
    assert w._trajectory(clipped, v)[9] == pytest.approx(1.)
    np.testing.assert_array_equal(w._turns(d), np.tile([.06, 0.], (6, 1)).T)


def test_common_turns_against_explicit_cross_lead_and_time_pairs():
    rng = np.random.default_rng(21)
    z = rng.normal(size=(15, 6))
    turn = w._turns(z)
    assert np.allclose(turn, (abs(z[:-1])+abs(z[1:])-abs(z[:-1]+z[1:]))/2)
    products = [np.outer(turn[:, j], turn[:, k]) for j in range(6) for k in range(6) if j != k]
    actual = sum(p.trace() for p in products)/np.sum(products)
    assert w._common(turn) == pytest.approx(actual-1/len(turn))
    aligned = np.zeros_like(turn)
    aligned[7, [1, 4]] = [1, 4]
    assert w._common(aligned) == pytest.approx(1.-1/len(turn))
    aligned[7, 1] = 0.
    assert w._common(aligned) == 0.


def test_local_turns_and_between_lead_differences():
    d = np.tile([1., -1., -2., -.5, 2.], (6, 1)).T
    same = w._repeat(d, 4*d)
    np.testing.assert_allclose(np.array(same)[[0, 1, 3, 4]], [1., 1., 1., 0.])
    d[2, 4] *= -1.
    assert w._repeat(d, -d)[-1] == pytest.approx(1.)
    a, b = np.array([0]), np.array([1])
    assert pairs._turn_distance(np.stack((d, -d)), a, b, relative=True)[0] == 0.


def test_ap_replay_reestimates_both_halves_and_handles_small_samples(monkeypatch):
    row = dict(noise=.1, drift=.2, offset=.3)
    rng = np.random.default_rng(444)
    orig = w._ao_predict
    calls = []

    def observed(x):
        calls.append(len(x))
        return orig(x)

    monkeypatch.setattr(w, "_ao_predict", observed)
    q = rng.normal(size=(11, 16, 12))
    code, fields, rep, amp, sig = w._segment(q, .05, np.zeros((11, 2)), row)
    assert calls == [11, 11, 6, 5]
    assert code.shape == (3, 192)
    assert len(fields) == len(w.FIELDS) and len(rep) == len(w.REPEAT)
    np.testing.assert_allclose(amp[:6], abs(sig[1]).sum(0))
    np.testing.assert_allclose(sig[0], np.median(np.diff(w._al_interpolate(q, w._al_offsets(q)),
                                                       axis=1)[:, :, 6:], 0))
    calls.clear()
    block = w._segment(np.zeros((5, 12, 12)), .02, np.zeros((5, 2)), row)
    assert calls == [5, 5]
    assert not block[0].any() and not block[2].any()
    assert all(np.isfinite(a).all() for a in block)


def test_match_halves_ties_with_original_joint_order():
    scores = np.array([[0, -.1, -.15, .1, .3, 0],
                       [0, -.1, -.15, .1, .3, 0],
                       [0, .2, -.1, -.1, .1, .2]])
    pos = np.arange(6) == 0
    labels = np.zeros((6, 5))
    hist, matched = pairs._flips(scores, pos, ~pos, labels, labels)
    assert hist == [2, 3, 0, 0, 0, 0, 2, 3]
    assert matched == {"lost": [(0, 1, 2)], "gained": [(0, 3, 4)]}
    labels[2, 1] = 1
    assert not pairs._flips(scores, pos, ~pos, labels, labels)[1]["lost"]
    scores[0, 4] = -1
    assert not pairs._flips(scores, pos, ~pos, labels, labels)[1]["gained"]


def test_tied_ranks_and_constant_distance():
    x = np.array([[1, 3, 4, 1], [1, 4, 1, 1], [2, 3, 6, 1], [3, 1, 1, 1]])
    values = pairs._correlations(x)
    assert values[0][-1] is None and values[1][-1] is None
    np.testing.assert_allclose(np.asarray(values)[:, :3].astype(float),
                               spearmanr(x[:, :3]).statistic[:2], atol=1.e-14)


def test_replay_matches_locked_support_and_ao_saturation():
    report = _read("ap_wave")
    assert report["fields"] == list(w.FIELDS) and report["repeat_fields"] == list(w.REPEAT)
    assert report["max_abs_error"] < 2.e-10
    assert report["unsupported"] == 18 and report["short"] == 21
    assert report["supported"]["n"] == 17033
    assert report["independent_halves"]["n"] == report["ten_plus"]["n"] == 13309
    assert report["five_to_nine"]["n"] == 17033-13309
    ao = _read("ao_wave")
    j = ao["fields"].index("P_time_saturation") - 24
    sat = np.asarray(report["supported"]["mean"])[:, w.FIELDS.index("saturation")]
    np.testing.assert_allclose(sat, np.asarray(ao["signal_sum"])[:, j]/17033, atol=1.e-12, rtol=0.)
    for pool in ("supported", "five_to_nine", "ten_plus"):
        m = dict(zip(w.FIELDS, np.asarray(report[pool]["mean"]).T, strict=True))
        np.testing.assert_allclose(m["saturation"], m["saturated_up"]+m["saturated_down"])
        for k in ("P", "Y", "U"):
            assert np.all(m[k+"_extra_fraction"] <= 1.) and np.all(m[k+"_extra_fraction"] >= 0.)


def test_public_reversals_project_onto_both_previous_ledgers():
    report = _read("ap_wave")["matches"]
    assert report["distances"] == list(pairs.DISTANCES)
    assert report["report_fields"] == list(pairs.REPORT)
    assert report["heads"] == list(pairs.HEADS)
    rows = [x["H01"] for x in report["folds"]]
    assert sum(row["n"] for row in rows) == 235
    assert sum(row["under_five"] for row in rows) == 8
    for i, row in enumerate(rows):
        hist = np.asarray(row["rank2"])
        assert hist.shape == (8,) and (hist >= 0).all()
        assert hist.sum() == 2*row["both_positive"]*row["both_negative"]
        assert row["both_positive"] == row["supported"]["n"]
        for name, bit in (("allocation", 1), ("innovation", 2)):
            ref = _read(name+"_history")["by_support"]["11"]["folds"][i]
            al = np.arange(8) & 4 != 0
            exp = np.arange(8) & bit != 0
            assert hist[al & ~exp].sum()/2 == ref["vs_al"]["fixed"]
            assert hist[~al & exp].sum()/2 == ref["vs_al"]["added"]
        assert row["lost"]["n"] <= (hist[1]+hist[5])/2
        assert row["gained"]["n"] <= (hist[2]+hist[6])/2
        for panel in (row["lost"], row["gained"], *(v["near"] for v in report["folds"][i].values())):
            assert panel["n"] > 0 and panel["positives"] <= panel["n"]
            assert panel["endpoints"] <= panel["n"]*3
            assert np.shape(panel["medians"]) == (3, 2, len(pairs.REPORT))
            assert np.shape(panel["correlations"]) == (2, 2, len(pairs.DISTANCES))
            assert np.all(np.add(panel["first_closer"], panel["second_closer"]) <= panel["n"])
