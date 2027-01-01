"""AF trajectory audit on synthetic records and the published grouped-fit aggregates."""

import numpy as np
import pytest

from policies.candidates.next_af.features import _af_codes
from scripts.next_hl import af_trajectory as audit


def test_stable_movement_direction_and_zero_vector():
    x = np.zeros((1, 4, 12))
    x[0, :, 0] = [.8, 0., -.8, .2]
    order, t = audit._movement(x)
    assert order.tolist() == [[1, 3, 0, 2]]
    assert t["position"].argmax(1).tolist() == [2, 0, 3, 1]
    assert t["moved"] == 4 and np.isnan(t["jitter"])
    assert t["slots"][0].tolist() == [1, 1, 1, 1]
    assert t["turns"][:, 0, :2].tolist() == [[1, 1], [2, 1]]
    assert t["turns"][:, 1, :2].tolist() == [[0, 0], [1, 1]]
    assert t["slots"][3].sum() == pytest.approx(np.sum((x-x[:, order[0]])**2))
    assert t["slots"][3].sum() > t["slots"][4].sum()
    assert np.isnan(audit._coherence(np.zeros((2, 16, 12))))


def test_jitter_and_consistency_equal_explicit_beat_pair_average():
    x = np.random.default_rng(3).normal(size=(4, 16, 12))
    order, timing = audit._movement(x)
    i, j = np.triu_indices(len(x), 1)
    dest = order.argsort(axis=1)
    assert timing["jitter"] == pytest.approx(abs(dest[i]-dest[j]).mean())
    for a, c in zip((x, np.take_along_axis(x, order[:, :, None], axis=1)),
                    timing["consistency"], strict=True):
        assert c == pytest.approx(2*np.sum(a[i]*a[j])/np.sum(a[i]**2+a[j]**2))


@pytest.mark.parametrize("beats", [1, 2, 7])
def test_replay_registered_controls_and_distinguish_median_from_B(beats):
    rng = np.random.default_rng(5)
    u = rng.normal(size=(beats, 16, 12))
    u /= np.sqrt(1+np.sum(u*u, axis=2, keepdims=True))
    r = np.tanh(rng.normal(size=(beats, 12, 12)))
    codes = _af_codes(u, r, audit.ARMS)
    stored = np.stack([codes[k] for k in audit.ARMS])
    row = audit._measure(u, r, stored)
    assert row["error"].max() < 1e-14
    for name in ("D", "W"):
        e = row["AF_"+name][0]
        eq = row["AFqrank_"+name][0]
        assert e[0] == pytest.approx(eq[0])
        assert (e[1] == pytest.approx(eq[1])) == (beats == 1)
        assert eq[2] == pytest.approx(72*eq[1]/(1+144*eq[1]))
    np.testing.assert_array_equal(row["AF_W"], row["AFrrank_W"])
    stored[1, 1] += 1e-5
    with pytest.raises(ValueError, match="replay"):
        audit._measure(u, r, stored)


def test_strata_and_independent_half_loss_layers():
    truth = np.array([True, False, False])
    # AC is tied twice, AE is correct twice, Q tied twice, AF correct then wrong.
    raw = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 2], [0, 0, 0], [0, 2, 2]], float)
    bins = {"test": np.array([1, 1, 2])}
    row = audit._partition(truth, raw, bins)
    # Only the lower layer (where AC, AE and Q are correct) can contribute damage.
    assert row["cells"]["test"][0][1] == [1, 1, 1, 1, 1, 2, 0, 0, 1]
    assert audit.effects([row], "test", 1, 2, "AC_AE_Q_agree")["contribution"] == -.25
    assert audit.effects([row], "test", 0, 0, "AC")["rate"] is None
    with pytest.raises(ValueError, match="stratum"):
        audit._partition(truth, raw, {"test": np.array([0, 1, 3])})


def test_public_af_trajectory_counts_and_direction():
    report = audit._read("af_trajectory")
    audit.check_public(report)
    assert report["supported"]["beats"] == 195714
    assert report["supported"]["Q"]["lower"] == 17028
    assert report["common_fn"]["at_most_01"][0]["n"] == 124
    for group, net in (("HYP_no_STTC", -560), ("STTC_MI", 166)):
        panel = report["outcomes"][group]
        for side in (0, 1):
            totals = [audit.effects(panel, "Q_drop", side, j, "AC_AE_Q_agree") for j in range(3)]
            assert sum(sum(x["net"]) for x in totals) == net


@pytest.mark.parametrize("field", ["direction", "support", "energy", "repair", "miss"])
def test_public_af_trajectory_rejects_drift(field):
    report = audit._read("af_trajectory")
    if field == "direction":
        report["supported"]["Q"]["turns"][0][1][1] += 1
    elif field == "support":
        report["folds"][0]["R"]["position"][2][1] += 1
    elif field == "energy":
        report["folds"][0]["blocks"]["AFqrank_D"]["energy"][1] += .01
    elif field == "repair":
        report["outcomes"]["STTC_MI"][0]["cells"]["Q_low"][1][1][1] += 1
    else:
        report["common_fn"]["at_most_01"][1]["n"] += 1
    with pytest.raises(ValueError):
        audit.check_public(report)
