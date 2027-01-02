"""Synthetic path, endpoint, half-split and public aggregate checks for AQ."""
import json

import numpy as np
import pytest

from policies.candidates.next_aq.features import _aq_channels
from scripts.next_hl import aq_wave as wave, aq_wave_pairs as pairs
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("steps,net,shared", [
    ([1., 1., 0.], [1., 1., 0.], [0., 0., 0.]),
    ([1., -1., 0.], [0., 0., 0.], [0., 0., 0.]),
    ([1., -1., 1.], [.5, 0., .5], [.5, 0., .5]),
    ([2., -1., 1.], [1.5, 0., .5], [.5, 0., .5]),
    ([1., -1., 1., -1.], [0., 0., 0., 0.], [0., 0., 0., 0.]),
    ([0., 0.], [0., 0.], [0., 0.]),
])
def test_parity_and_direction(steps, net, shared):
    p = np.outer(steps, [-1., 1.])
    f, g, width, count, a, multi, error = wave._bands(p)
    np.testing.assert_allclose(a, np.outer(net, [1., 1.]))
    np.testing.assert_allclose(multi, np.outer(shared, [1., 1.]))
    np.testing.assert_allclose(f*abs(p), a)
    np.testing.assert_allclose(g*abs(p).sum(0), abs(p.sum(0)))
    np.testing.assert_allclose((width*count).sum(0), abs(p).sum(0))
    assert error < 1.e-12


@pytest.mark.parametrize("m,scale", [(15, .05), (11, .02)])
def test_angle_replay_and_chord(m, scale):
    p = np.random.default_rng(881).normal(size=(m, 6))*.01
    p[:, 1] = 0.
    p[2, 3] = 0.
    code, angle, u = wave._angles(p, scale)[:3]
    raw, norm = _aq_channels(p, scale)[:2]
    expected = raw/np.sqrt(2.*(norm**2+1.))
    np.testing.assert_allclose(code.reshape(expected.shape), expected, atol=2.e-13)
    np.testing.assert_array_equal(angle[2, :-1], np.roll(angle[0, :-1], m//2, axis=0))
    np.testing.assert_array_equal(code[2, -1], code[1, -1])
    np.testing.assert_allclose(((code-code[0])**2).sum(2), 4*u*u*np.sin((angle-angle[0])/2.)**2,
                               atol=2.e-15)
    assert not wave._angles(np.zeros_like(p), scale)[0].any()


def test_independent_clock_halves_and_zero_signals():
    x = np.random.default_rng(655).normal(size=(5, 12, 12))*.04
    args = np.repeat(x, 2, axis=0), .02, np.zeros((10, 2)), dict(noise=.002, drift=.03)
    c, values, rep, _ = wave._segment(*args)
    assert c.shape == (3, 144)
    assert values.shape == (len(wave.FIELDS),)
    r = dict(zip(wave.REPEAT, rep, strict=True))
    for k in ("return_time", "net_time", "return_last", "net_last", "local", "flat_delta"):
        assert r[k] == pytest.approx(1.)
    assert r["weighted_angle_deg"] == pytest.approx(0.)
    zeros = wave._segment(np.zeros_like(args[0]), *args[1:])
    assert not zeros[0].any() and np.isfinite(zeros[1]).all() and not zeros[2].any()


def test_pair_ties_and_denominators():
    pos = np.array([1, 1, 0, 0], bool)
    raw = np.array([[0., 1., 0., 1.], [1., .5, 0., 1.]])
    d = pairs._delta(raw, pos, ~pos)
    np.testing.assert_array_equal(d, [[-1, -1], [0, 1]])
    assert pairs._ledger(d) == dict(n=4, won=.5, lost=1., net=-.5)
    assert pairs._endpoint(d, 1)["worst"] == -1.
    x = np.ones((2, 2, len(wave.FIELDS)))
    for panel in pairs._quarters(d, x, np.full(2, 5)).values():
        assert panel[0]["net"] == [-.5, 0., 0.]


def test_matching_uses_stable_same_label_negatives():
    p = np.arange(5) == 0
    labels = np.array([[1], [0], [0], [1], [0]])
    raw = np.array([[0., 1., -.1, -.2, 0.], [0., -.2, -.1, -.2, 0.]])
    x = np.ones((len(p), 2, len(wave.FIELDS)))
    ans = pairs._matches(raw, p, ~p, labels, x)
    assert ans["won"]["n"] == 0 and ans["lost"]["n"] == 1
    assert ans["lost"]["gaps"] == [.2, .1]


@pytest.fixture(scope="module")
def public():
    return json.loads((PUBLIC/"aq_wave.json").read_text(encoding="utf-8"))


def test_aggregate(public):
    assert public["fields"] == list(wave.FIELDS) and public["repeat_fields"] == list(wave.REPEAT)
    assert (public["records"], public["no_beats"], public["under_five"], public["beats"]) == (
        17072, 18, 21, 195667)
    assert public["max_abs_error"] < wave.TOL and public["max_travel_error"] < wave.TOL
    assert public["short"]["n"] + public["many"]["n"] == public["supported"]["n"] == 17033
    assert public["many"]["n"] == public["halves"]["n"] == 13309
    for j, row in enumerate(public["supported"]["mean"]):
        m = dict(zip(wave.FIELDS, row, strict=True))
        assert m["total_mV"] == pytest.approx(m["single_mV"]+m["twice_mV"]+m["three_plus_mV"])
        assert m["total_mV"] == pytest.approx(m["return_mV"]+m["net_mV"])
        assert m["net_mV"] == pytest.approx(m["single_mV"]+m["shared_net_mV"])
        for key in wave.ARMS[1:]:
            assert m[key+"_last_net"] == m["AQ_last_net"]
            assert m[key+"_last_return"] == m["AQ_last_return"]
            assert m[key+"_time_net"]+m[key+"_time_return"] == pytest.approx(
                m["AQ_time_net"]+m["AQ_time_return"])
            assert m[key+"_delta2"] == pytest.approx(m[key+"_return2"]+m[key+"_net2"])
        assert m["AQshift_delta2"]*17033 == pytest.approx([1627.54, 4141.38][j], abs=.005)
        assert m["AQflat_delta2"]*17033 == pytest.approx([653.67, 1280.65][j], abs=.005)


def test_public_pairs(public):
    folds = public["folds"]
    assert [r["fold"] for r in folds] == list(range(5))
    for group, expected in (("STTC", [309, -251, 105, 239, -123]),
                            ("HYP", [1156, 85, -417, 185, -249])):
        assert [r[group]["AQshift"]["net"] for r in folds] == expected
        for r in folds:
            data = r[group]
            for arm in wave.ARMS[1:]:
                d = data[arm]
                assert d["n"] == d["pos"]["n"]*d["neg"]["n"]
                for field in ("n", "won", "lost", "net"):
                    assert sum(z[field] for z in d["four"]) == d[field]
                assert d["net"] == d["won"]-d["lost"]
                assert d["both"]["n"] == data["positive"]["supported"]*data["negative"]["supported"]
                for event in ("won", "lost"):
                    assert d["target"]["matched"][event]["n"] <= d["target"][event]
    assert sum(r["HYP"]["AQshift"]["H01"]["n"] for r in folds) == 543399
    assert sum(r["HYP"]["AQshift"]["four"][0]["net"] for r in folds) == 494
    assert sum(r["STTC"]["AQshift"]["four"][3]["net"] for r in folds) == -75


def test_report_tables(public):
    report = (PUBLIC/"aq_wave.md").read_text(encoding="utf-8")
    signed = lambda n: f"{n:+.0f}".replace("-", "−")
    for j, segment in enumerate(wave.BLOCKS):
        sums = np.array(public["supported"]["mean"][j])*public["supported"]["n"]
        row = dict(zip(wave.FIELDS, sums, strict=True))
        for name in wave.ARMS:
            cols = ("time_return", "time_net", "last_return", "last_net")
            values = [f"{row[name+'_'+k]:.2f}" for k in cols]
            values.append("0" if name == "AQ" else f"{row[name+'_delta2']:.2f}")
            assert f"| {segment} | {name} | " + " | ".join(values) + " |" in report
    for i, fold in enumerate(public["folds"]):
        cohort = fold["HYP"]["H01"]
        flat, shift = (fold["HYP"][k]["H01"] for k in ("AQflat", "AQshift"))
        median = dict(zip(fold["fields"], cohort["median"][1], strict=True))
        repeat = dict(zip(fold["repeat_fields"], cohort["halves"][1], strict=True))
        assert (f"| {i} | {cohort['supported']} | {cohort['many']} | {shift['n']} | "
                f"{signed(flat['net'])} | {signed(shift['net'])} | {median['AQshift_weighted_deg']:.2f}° | "
                f"{median['AQshift_delta2']:.3f} | {repeat['local']:.3f} |").replace(" 0.", " .") in report
        if i in (0, 3, 4):
            for name in ("HYP", "STTC"):
                row = fold[name]["AQshift"]
                cells = [row, *row["four"], row["both"]]
                assert f"| {i} | {name} | " + " | ".join(signed(x["net"]) for x in cells) + " |" in report
