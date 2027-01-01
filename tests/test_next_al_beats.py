"""Synthetic geometry, AL fallbacks, and public grouped-fit aggregates only."""

import json

import numpy as np
import pytest

from policies.candidates.next_al.features import _al_codes, _al_interpolate
from scripts.next_hl.al_beats import (
    ARMS, _clock, _coupling, _geometry, _half, _lead_time, _profile, _record,
    _repeat, _replay, _spatial, _timing_residual,
)
from scripts.next_hl.al_beats_summary import CLOCK, JOINT, REPEAT, SHAPE, _crossed, _locations
from scripts.next_hl.split import ROOT


def _waves(k):
    rng = np.random.default_rng(11)
    return rng.normal(size=(k, 16, 12)), rng.normal(size=(k, 12, 12))


@pytest.mark.parametrize("k", [1, 4, 5, 10, 13])
def test_replay_and_short_fallback(k):
    q, r = _waves(k)
    old, check = (np.zeros((3, 2, 11)) for _ in range(2))
    original = _al_codes(q, r, ARMS, old)
    codes, reg, wrong, errors = _replay(q, r, check)
    np.testing.assert_array_equal(old, check)
    np.testing.assert_array_equal(np.column_stack(codes), np.stack([original[k] for k in ARMS]))
    for j, raw in enumerate((q, r)):
        other = np.roll(errors[j], -(k//2), axis=0)
        np.testing.assert_array_equal(reg[j], _al_interpolate(raw, errors[j]))
        np.testing.assert_array_equal(wrong[j], _al_interpolate(raw, other))
        if k < 5:
            assert not errors[j].any() and _geometry(codes[j]) == {}


def test_no_support_and_nonzero_cache_rejected():
    x = np.zeros((12, 5000))
    a = np.zeros((4, 336))
    ref = np.zeros((3, 2, 11))
    assert _record(x, a, ref) == (dict(beats=0, detected=0), 0.)
    with pytest.raises(ValueError, match="Nonzero AL"):
        _record(x, a+1., ref)


def test_clock_reconstruction_and_clipping():
    e = np.array([[1., -1.], [-1., 1.], [-.5, -.5], [0., 0.]])
    span = np.tile([-40., 50.], (4, 1))
    s = _clock(e, span, 16)
    assert (s["clip0"], s["clip1"], s["clip_any"], s["clip_both"]) == (1, 2, 2, 1)
    assert (s["edge0"], s["edge1"], s["edge_any"], s["edge_clip"]) == (2, 2, 2, 2)
    assert np.isnan(s["span_match"]) and np.isnan(s["mid_match"])
    assert s["lost"] == pytest.approx(.5)
    assert s["shift_ms"] == pytest.approx(1.5)
    assert s["stretch_ms"] == pytest.approx(np.sqrt(18.))
    ramp = np.broadcast_to(np.arange(16)[None, :, None], (4, 16, 12))
    pos = _al_interpolate(ramp, e)[:, :, 0]
    assert pos[:, 0].mean()*6 == s["start_in"]
    assert (15-pos[:, -1]).mean()*6 == s["end_in"]
    assert np.all(np.diff(pos, axis=1) > 0)
    with pytest.raises(ValueError, match="Invalid AL"):
        _clock(e*2, span, 16)


def test_transverse_and_full_angles_are_different():
    u, p, q = np.eye(3)
    stats = _geometry((.8*u+.6*p, .8*u+.6*q, .8*u-.6*p, u))
    assert stats["angle"] == pytest.approx(90)
    assert stats["delta_angle"] == pytest.approx(np.degrees(np.arccos(.1)))
    assert stats["flip_angle"] == pytest.approx(180-stats["base_angle"])
    assert stats["delta2"] == pytest.approx(.4)


def test_location_ignores_dc_gain_and_flat_leads():
    q, _ = _waves(11)
    q[:, :, -1] = 0
    a, ok = _lead_time(q)
    b, also = _lead_time(10.-2*q)
    assert not ok[-1] and np.array_equal(ok, also)
    assert np.all((a >= 0) & (a <= 1))
    np.testing.assert_allclose(a, b, atol=1e-13)
    assert _spatial((a.mean(0), ok), (b.mean(0), also)) == pytest.approx(1.)
    assert np.isnan(_spatial((a.mean(0), ok), (a.mean(0), np.zeros(12, bool))))


def test_common_clock_level_and_amplitude_are_projected_out():
    q, _ = _waves(11)
    h = q[0]
    t = np.arange(-5, 6)[:, None, None]
    y = h + t*(np.gradient(h, axis=0)+h*np.arange(12)+3.)
    np.testing.assert_allclose(_timing_residual(y), 0., atol=1e-12)
    y[:, :, 4] += t[:, :, 0]*np.gradient(h[:, 4])
    residual = _timing_residual(y)
    assert np.linalg.norm(residual) > 1.
    np.testing.assert_allclose(residual.mean(0), 0., atol=1e-12)


def test_residual_pairing_and_profile():
    q, _ = _waves(11)
    x, y = _timing_residual(q[:, :8]), _timing_residual(q[:, 8:])
    assert _coupling(x, x)["same"] == pytest.approx(1.)
    shifted = np.roll(x, len(x)//2, axis=0)
    assert _coupling(x, shifted)["other"] == pytest.approx(1.)
    assert _coupling(x, np.roll(x, 6, axis=1))["lead"] == pytest.approx(1.)
    vector, valid = _profile(x, y)
    assert valid.all()
    np.testing.assert_allclose(vector, [np.corrcoef(a, b)[0, 1] for a, b in zip(x.T, y.T, strict=True)])


def test_independent_halves_identical_when_replicated():
    q, r = _waves(6)
    a, b = _half(q, r), _half(q.copy(), r.copy())
    stats = _repeat(a, b)
    for key in ("Q_same", "R_same", "Q_aligned", "R_aligned", "Q_change", "R_change",
                "Q_reg_time", "R_reg_time", "reg_pair", "raw_pair"):
        assert stats[key] == pytest.approx(1.)


def test_location_sensitivity_same_replay_and_lead_order():
    q, r = _waves(13)
    result = _locations(q, r)
    repeat = _repeat(_half(q[::2], r[::2]), _half(q[1::2], r[1::2]))
    assert _crossed(result["all"], result["all"]) == pytest.approx(repeat["reg_across"])
    mask = np.ones(12, dtype=bool)
    side = (np.tile([-1., 1.], (6, 1)).T.ravel(), mask)
    same = [(side, side)]*2
    assert _crossed(same, same, 6) == pytest.approx(-1.)
    assert _crossed(same, same) == pytest.approx(1.)


def _public():
    return json.loads((ROOT / "arena/next/al_beats.json").read_bytes())


def test_support_and_reduction_totals():
    out = _public()
    assert out["split"] == "fit" and out["records"] == 17072 and out["max_error"] < 2e-10
    assert (out["supported"], out["beats"], out["registered"], out["registered_beats"],
            out["repeat"]) == (17054, 195714, 17033, 195667, 13309)
    assert out["joint"]["eligible"]["gap_ms"][1] >= 22.
    for side, data in out["blocks"].items():
        counts = data["counts"]
        assert counts["clip_any"] == counts["clip0"]+counts["clip1"]-counts["clip_both"]
        assert counts["edge_any"] <= counts["edge0"]+counts["edge1"]
        assert (counts["edge0"], counts["edge1"]) == dict(Q=(13357, 20050), R=(11959, 15083))[side]
        assert data["delta_ss"] == pytest.approx(dict(Q=41.07246, R=52.89074)[side], abs=5e-6)
        assert data["eligible"]["advantage"][1] == pytest.approx(
            data["eligible"]["reduction"][1]-data["eligible"]["other"][1])
        assert data["HYP_CD"]["n"] == 227 and data["STTC_MI"]["n"] == 1050
        assert sum(data[f"stable_amp_{j}"]["n"] for j in range(4)) == data["stable"]["n"]
        for field in (side+"_amp", "bpm", "drift", "noise", "offset"):
            assert sum(data[f"{field}_{j}"]["n"] for j in range(4)) == 17033


def test_public_fold_aggregation_and_matching():
    out = _public()
    assert len(out["sample"]) == 5
    for sample in out["sample"]:
        for name in ("all", "interior"):
            row = sample[name]
            assert 0 < row["n"] <= 128
            assert len(row["sums"]) == 3 and max(map(abs, row["sums"])) <= row["n"]
    for key, data in (*out["blocks"].items(), ("joint", out["joint"])):
        assert sum(v["n"] for v in data["folds"]) == data["eligible"]["n"] == 17033
        for name in JOINT if key == "joint" else CLOCK+SHAPE+REPEAT:
            n, value, _, _ = data["eligible"][name]
            folds = [v[name] for v in data["folds"]]
            assert n == sum(v[0] for v in folds)
            assert value == pytest.approx(sum(v[0]*v[1] for v in folds)/n, abs=1e-12)
            if name.startswith(("odd_", "half_")):
                assert n <= 13309
    for rows in out["matches"]["groups"].values():
        assert len(rows) == 5
        for row in rows:
            assert row["negatives"] <= 2*row["n"]
            assert max(row["gaps"]) <= .05*row["n"]
            for k in out["matches"]["fields"]:
                assert all(0 <= x <= row["n"] for x in row[k][-2:])


def test_report_angles_repeatability_and_strata():
    out = _public()
    doc = (ROOT / "arena/next/al_beats.md").read_text(encoding="utf-8")
    for side, data in out["blocks"].items():
        v = data["eligible"]
        angles = [f"{v[k][1]:.3f}" for k in ("base_angle", "angle", "delta_angle", "flip_angle")]
        assert f"| {side} | " + " | ".join(angles) + " |" in doc
        for split, name in (("odd", "奇偶"), ("half", "前后")):
            repeat = [f"{v[split+'_'+k][1]:.4f}".lstrip("0") for k in
                      ("same", "aligned", "change", "other", "flip")]
            assert f"| {side} {name} | " + " | ".join(repeat) + " |" in doc
    for name in ("Q_amp_0", "Q_amp_3", "drift_0", "drift_3", "bpm_0", "bpm_3", "short", "repeat_1", "top_1"):
        parts = []
        for side in "QR":
            row = out["blocks"][side][name.replace("Q_", side+"_")]
            parts.append(f"{row['edge_rate'][1]*100:.2f} / {row['reduction'][1]*100:.2f}")
        assert " | ".join(parts) in doc
    for group in out["matches"]["groups"].values():
        n = sum(v["n"] for v in group)
        parts = [f"{sum(v[k][3] for v in group)/n:.2%}" for k in ("odd_reg_across", "reg_same")]
        assert " | ".join(parts) in doc
