"""Synthetic checks for Fisher order, half-loss, pooling and threshold switches."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.next_hl import fisher_pairs as fp


def test_layout_tracks_T_names_and_rejects_a_swapped_order():
    with fp.observe.package() as mod:
        inf = mod.inference
        cols = fp._layout(inf)
        names = list(inf.FEATURE_NAMES)
    ids = np.arange(2534)
    np.testing.assert_array_equal(np.sort(np.concatenate([ids[c] for c in cols])), ids)
    assert [len(ids[c]) for c in cols] == [384, 384, 1766]
    names[583], names[967] = names[967], names[583]
    with pytest.raises(ValueError, match="Fisher order"):
        fp._layout(SimpleNamespace(SECOND_ORDER=True, N_COMPONENTS=24, N_PCS=16,
                                   FEATURE_NAMES=tuple(names)))


def test_half_losses_among_shared_repaired_and_new_ties():
    truth = np.array([True, False, False, False])
    raw = np.array([[0., 1., 0., -1.], [0., 0., 1., 0.]])
    parts = np.zeros((*raw.shape, 3))
    parts[..., 2] = raw
    result = fp._finish(fp._fold(truth, raw, parts), "J")
    assert result["loss"] == [1.5, 2.]
    assert result["ties"] == [1, 2]
    assert [result[key]["mass"] for key in fp.CELLS] == [.5, 1., 1.]
    assert result["fixed"]["J"]["mean"] == [0., 0., -1., 0., -1.]
    assert result["introduced"]["K"]["negative"] == [0., 0., .5, 0., .5]
    assert result["shared"]["K"]["positive"] == [0.] * 5
    assert result["shared"]["delta"]["mean"] == [0.] * 5
    assert result["shared"]["delta"]["negative"][-1] == .5


@pytest.mark.parametrize("n", [1, 73])
def test_blocked_matches_independent_pair_enumeration(n):
    truth = np.arange(n + 8) < n
    parts = np.random.default_rng(29).integers(-3, 4, (2, n + 8, 3)).astype(float)
    raw = parts.sum(-1) + .125
    row = fp._finish(fp._fold(truth, raw, parts), "T")
    pairs = []
    for i in np.flatnonzero(truth):
        for j in np.flatnonzero(~truth):
            d = parts[:, i] - parts[:, j]
            values = np.column_stack((d, d[:, :2].sum(1), raw[:, i] - raw[:, j]))
            a, b = ((1 - np.sign(values[:, -1])) / 2).tolist()
            pairs.append(([max(a-b, 0), max(b-a, 0), min(a, b)], values))
    for k, cell in enumerate(fp.CELLS):
        weight = np.array([w[k] for w, _ in pairs])
        old, new = np.stack([v for _, v in pairs], axis=1)
        assert row[cell]["mass"] == weight.sum()
        for key, x in (("T", old), ("K", new), ("delta", new - old)):
            stats = row[cell][key]
            if not weight.sum():
                assert stats is None
                continue
            for label, values in (("mean", x), ("positive", x > 0), ("negative", x < 0)):
                np.testing.assert_allclose(stats[label], np.average(values, axis=0, weights=weight),
                                           rtol=0, atol=5.1e-9)
            assert stats["opposed"] == pytest.approx(np.average(x[:, 0] * x[:, 1] < 0,
                                                               weights=weight), abs=5.1e-9)


def test_no_pairs_across_folds_and_empty_cells_are_null():
    rows = []
    for label in (True, False):
        truth = np.full(3, label)
        parts = np.zeros((2, 3, 3))
        rows.append(fp._fold(truth, parts.sum(-1), parts))
    result = fp._finish(fp._sum_counts(rows), "J")
    assert result["positive"] == result["negative"] == 3 and result["pairs"] == 0
    assert all(result[k]["delta"] is None for k in fp.CELLS)
    json.dumps(result, allow_nan=False)


def test_corrupt_margin_or_count_is_rejected():
    truth = np.array([True, False])
    raw = np.array([[0., 1.], [0., 1.]])
    parts = np.zeros((*raw.shape, 3))
    with pytest.raises(ValueError, match="raw margin"):
        fp._fold(truth, raw, parts)
    parts[..., 1] = raw
    row = fp._fold(truth, raw, parts)
    row["loss"][1] = 0
    with pytest.raises(ValueError, match="loss identity"):
        fp._finish(row, "J")
    with pytest.raises(ValueError, match="Misaligned"):
        fp._fold(truth, raw + [[0., 0.], [2., 0.]], parts)


def test_switches_exclude_STTC_and_treat_exact_half_as_negative():
    labels = np.zeros((4, 5), bool)
    c, s = fp.CLASSES.index("HYP"), fp.CLASSES.index("STTC")
    labels[:3, c] = True
    labels[2, s] = True
    arms = {}
    for name, p in (("J", [.75, .5, .75, .6]), ("K", [.5, .75, .5, .6])):
        prob = np.zeros((4, 5))
        prob[:, c] = p
        parts = np.zeros((4, 5, 3))
        parts[:, :, 0] = prob * 2
        parts[:, :, 1] = -prob
        arms[name] = dict(scores=prob + .15, prob=prob, parts=parts)
    out = fp._misses(labels, arms)
    assert out["new_fn"]["n"] == out["recovered"]["n"] == 1
    assert out["new_fn"]["rank"]["introduced"] == 1
    assert out["recovered"]["rank"]["fixed"] == 1
    np.testing.assert_allclose(out["new_fn"]["delta"]["sums"], [-.5, .25, 0., -.25, -.25])
    assert out["new_fn"]["delta"]["opposed"] == 1


def test_public_fold_masses_signs_and_means_reconcile_without_caches():
    data = json.loads((fp.PUBLIC / "fisher_pairs.json").read_bytes())
    locks = json.loads((fp.PUBLIC / "grouped_constraint.json").read_bytes())["folds"]
    assert data["held_out_fit_records"] == 17072 and data["folds"] == list(fp.FOLDS)
    assert data["fields"] == list(fp.FIELDS)
    assert max(max(f.values()) for f in data["max_abs_replay_error"]) < fp.ATOL
    for ref in fp.REFS:
        groups = data["comparisons"][ref]
        assert set(groups) == set(fp.GROUPS)
        for key, group in groups.items():
            table = "classes" if key in fp.TARGETS else "groups"
            for i, row in zip(fp.FOLDS, group["folds"], strict=True):
                for j, arm in enumerate((ref, "K")):
                    lock = locks[arm][i][table][key]
                    assert row["loss"][j] == lock["loss"] and row["ties"][j] == lock["ties"]
                    assert row["pairs"] == lock["pairs"]
                    assert row[fp.CELLS[j]]["mass"] + row["shared"]["mass"] == lock["loss"]
            for key_cell in fp.CELLS:
                cells = [r[key_cell] for r in group["folds"]]
                total = group["total"][key_cell]
                assert sum(v["mass"] for v in cells) == total["mass"]
                for arm in (ref, "K", "delta"):
                    stats = total[arm]
                    if not total["mass"]:
                        assert stats is None
                        continue
                    a, b, other, fisher, raw = stats["mean"]
                    assert abs(a + b - fisher) < 2e-9 and abs(fisher + other - raw) < 2e-9
                    assert np.all(np.add(stats["positive"], stats["negative"]) <= 1 + 1e-8)
                    for field in ("mean", "positive", "negative", "opposed"):
                        sums = sum(v["mass"] * np.asarray(v[arm][field]) for v in cells if v["mass"])
                        np.testing.assert_allclose(sums / total["mass"], stats[field],
                                                   rtol=0, atol=1.1e-8)
    cases = data["hyp_without_sttc_J_to_K"]
    assert cases["new_fn"]["n"] == 43 and cases["recovered"]["n"] == 11
    assert cases["new_fn"]["rank"]["net"] == -922
    assert cases["new_fn"]["delta"]["mean"][3:] == pytest.approx([-.048058194, -.092466591])
