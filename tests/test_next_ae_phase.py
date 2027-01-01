"""Synthetic invariants and the public grouped-fit AE phase ledger."""

import numpy as np
import pytest

from policies.candidates.next_ae.features import _ae_codes
from scripts.next_hl import ae_phase as audit


def test_signed_products_match_outer_and_parallel_has_no_skew():
    a = np.linspace(-.5, .5, 12)[None]
    b = np.tile(a[:, None], (1, 12, 1))
    z, energy, err = audit._blocks(a, b)
    assert z.shape == (1, 2, 12, 66) and err < 1e-14
    assert not z[:, 1].any()
    np.testing.assert_allclose(energy.sum(), (a*a).sum()**2 - (a**4).sum())
    np.testing.assert_array_equal(z, -audit._blocks(-a, b)[0])


def _strip(count):
    rng = np.random.default_rng(8)
    value = rng.normal(size=(count, 12))
    r = np.tanh(rng.normal(size=(count, 12, 12)))
    peak = rng.integers(5, 30, size=(count, 12))
    return ((value, r, peak, np.minimum(peak, 30-peak), np.ones(12, bool)),
            _ae_codes(np.tanh(value/.3), r, audit.ARMS))


@pytest.mark.parametrize("count", [1, 2, 9])
def test_order_of_shrink_sort_and_median(count):
    sample, codes = _strip(count)
    row, errors = audit._measure(sample, codes)
    assert max(errors.values()) < 1e-14
    assert row["phase_shift"] > 0 and row["b2_shift"] > 0
    assert row["AE_S_beats"]+row["AE_A_beats"] < row["pre_h"]
    assert (row["AEpool_S_delta"] == 0) == (count == 1)
    assert row["AEsort_A_delta"] > 0
    assert row["AEsort_A_beats"]-row["AE_A_beats"] == pytest.approx(row["moved_to_A"])
    for arm in audit.ARMS:
        for j, block in enumerate(("S", "A")):
            assert row[f"{arm}_{block}_record"] == pytest.approx(
                (codes[arm].reshape(2, -1)[j]**2).sum())
    codes["AEsort"][5] += 1e-5
    with pytest.raises(ValueError, match="audit failed"):
        audit._measure(sample, codes)


def test_peak_delay_excludes_invalid_weak_and_boundary_positions():
    value = np.array([[.025, -.3, .9, -.02, .4] + [0.]*7])
    peak = np.array([[10, 25, 36, 88, 90] + [0]*7])
    edge = np.array([[2, 17, 28, 2, 0] + [0]*7])
    ok = np.arange(12) < 5
    r = audit._peaks(value, peak, edge, ok)
    assert [r[k] for k in ("accepted", "weak", "subscale", "core", "edge", "core_edge")] == [5, 1, 1, 3, 2, 1]
    assert [r[k] for k in ("spread", "interior", "strong")] == [160, 22, 22]
    assert r["by_lead"][5].tolist() == [0, -11, 11] + [0]*9
    ok[1] = False
    assert audit._peaks(value, peak, edge, ok)["strong"] == -1
    assert audit._sample(np.zeros((12, 5000))) is None


def test_aggregation_keeps_ties_and_both_endpoint_populations():
    truth = np.array([True, True, False, False])
    scores = np.repeat(np.array([[1., 3., 1., 2.]]), len(audit.HEADS), axis=0)
    scores[1] = [2., 1., 1., 1.]
    mass = audit._endpoints(truth, scores)
    # First positive repairs half a tie and a full loss, second introduces two ties.
    assert mass[:, 0].tolist() == [[3, 0], [0, 2], [1, 1], [2, 1]]
    bins = {k: np.array([0, 1, 0, 1]) for k in audit.LEVELS}
    part = audit._partition(truth, scores, bins)
    for side in (0, 1):
        cells = [audit.effects([part], "strong", level, side, "AC") for level in range(4)]
        assert sum(r["mean_contribution"] for r in cells) == .125
        assert cells[2]["mean_rate"] is None
    with pytest.raises(ValueError, match="comparison"):
        audit._endpoints(truth, scores[:, :3])
    bins["edge"][0] = 100
    with pytest.raises(ValueError, match="stratum"):
        audit._partition(truth, scores, bins)


def test_public_half_pairs_coverage_and_energy():
    report = audit._read("ae_phase")
    audit.check_public(report)
    total = report["supported"]
    assert sum(r["n"] for r in report["by_support"]) == total["n"]
    assert sum(r["n"] for r in report["by_delay"]) == total["delays"]["strong"]["n"]
    assert sum(r["beats"] for r in report["by_support"]) == total["beats"] == 195714
    for panel in report["outcomes"].values():
        for side in (0, 1):
            for axis in audit.LEVELS:
                assert len(panel[0]["cells"][axis][0][side]) == 11
    sttc = report["outcomes"]["STTC_MI"]
    assert sum(audit.effects(sttc, "support", j, 1, "AEsort")["net"] for j in range(5)) == -4
    assert sum(audit.effects(sttc, "strong", j, 0, "AC")["net"] for j in range(4)) == 463


@pytest.mark.parametrize("field", ["normalization", "pair", "peak", "replay"])
def test_public_audit_rejects_drift(field):
    report = audit._read("ae_phase")
    if field == "normalization":
        report["folds"][2]["blocks"]["AEsort_A"]["beat_energy"] += .01
    elif field == "pair":
        report["outcomes"]["HYP"][0]["cells"]["strong"][1][0][1] += 1
    elif field == "peak":
        report["leads"]["V6"][2] += 1
    else:
        report["max_error"]["code"] = audit.TOL
    with pytest.raises(ValueError):
        audit.check_public(report)
