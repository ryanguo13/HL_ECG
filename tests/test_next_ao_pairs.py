"""Cross-check the AO audit using synthetic ranks and released totals only."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ao_pairs as a
from scripts.next_hl.split import PUBLIC


def test_exhaustive_half_ranks_with_two_deletions_and_two_support_bits():
    # All strict patterns plus a tie for each arm, followed by a joint tie.
    strict = np.array(list(product((-1, 1), repeat=len(a.ARMS))))
    grid = np.vstack([strict, *(strict[:5]*(np.arange(len(a.ARMS)) != j)
                                for j in range(len(a.ARMS))), np.zeros((1, len(a.ARMS)), int)])
    y = np.zeros((len(grid)+2, 5), bool)
    y[:2, 3:] = y[2:, 0] = True
    scores = np.zeros((len(a.ARMS), len(y)))
    scores[:, 2:] = -grid.T
    beats = np.arange(len(y)) % 2 + 4
    panel, events, kind = a._panel(y, scores, "HYP", beats)
    assert panel["ties"][1][0] == [12]*len(a.ARMS)
    for key in a.STRATA:
        p, n = a._select("001", key[0]), a._select("000", key[1])
        hist = a._hist(panel, p, n)
        ends = a._endpoints(events, np.where(y[:, 4], p[kind], n[kind]))
        rows = grid[(beats[2:] >= 5) == (key[1] == "1")]
        wrong = dict(zip(a.ARMS, np.vstack([rows < 0, rows <= 0]).astype(int).T, strict=True))
        al, ao, q, an, nq = (wrong[k] for k in ("AL", "AO", "AOq", "AN", "ANq"))
        new = (al == wrong["AC"]) & (al == wrong["ALsame"]) & (al == an) & (al == nq)
        expect = dict(AO=al-ao, drop_r=ao-q, restore=(ao-q)*(q == al), extra=(ao-q)*(ao == al),
                      ao_new=(al-ao)*new, drop_new=(ao-q)*new*(ao == al),
                      direct=an-ao, undo_an=(an-ao)*(ao == al), extra_an=(an-ao)*(an == al),
                      both=(al-ao)*(an != al), same_drop=(ao-q)*(ao == an)*(q == nq),
                      opposite_drop=(ao-q)*(ao == nq)*(q == an), only_drop=(ao-q)*(an == nq))
        assert set(ends) == set(expect)
        assert hist.sum() == 2*len(rows)
        for route, delta in expect.items():
            mass = [int((delta == sign).sum()) for sign in (1, -1)]
            assert a.codec._mass(hist, a.GAIN[route]) == mass
            assert all(side[4:6] == mass for side in ends[route])
    doc = {"folds": [{"HYP": panel}]}
    assert a.summary(doc, "HYP_000_0")["delta"] is None
    assert a.summary(doc, a.CD)["pairs"] == [2*len(grid)]
    assert a.summary(doc, a.OTHER)["pairs"] == [0]


@pytest.mark.parametrize("bad", [np.nan, -1, 3.5])
def test_bad_support_rejected(bad):
    with pytest.raises(ValueError, match="beat counts"):
        a._panel(np.ones((2, 5), bool), np.zeros((len(a.ARMS), 2)), "HYP", np.array([5, bad]))


@pytest.mark.parametrize("key,sign", [("repair", -1), ("loss", 1)])
@pytest.mark.parametrize("base,strict,old", [("AO", "ao_new", "ANq"), ("drop_r", "drop_new", "AL")])
def test_match_uses_full_labels_strict_prior_and_initial_margin(key, sign, base, strict, old):
    y = np.zeros((6, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, 1.3], (len(a.ARMS), 1))
    gap[1, 1] *= -1
    j = a.COLUMNS[base].index(old)
    gap[1, 3] = gap[j, 4] = 0

    def take(route):
        assert a.COLUMNS[route] == a.COLUMNS[base]
        return a.codec._matched(y, -gap, 2, np.ones(len(y), bool), a.START[route])[key]

    assert take(base)["sums"][1][0] == sign*1.2
    assert take(base)["flips2"][1][j] == 1
    assert take(strict)["sums"][1][0] == sign*1.3
    gap[0, 5] = sign*2
    assert take(strict)["n"] == 1
    gap[0, 5] = sign*2.01
    assert take(strict)["eligible"] == 1 and take(strict)["n"] == 0
    gap[j, 1] *= -1
    assert take(strict)["eligible"] == 0 and take(base)["n"] == 1


@pytest.mark.parametrize("field", ["ANq", "AOsort", "ALsame", "support", "ties", "endpoints", "matches"])
def test_public_drift_rejected(field):
    report = a._read("ao_pairs")
    row = report["folds"][0]
    if field in a.ARMS:
        slots, counts = row["HYP"]["rank2"]
        j = int(np.argmax(counts))
        idx = slots[j] ^ int(a.codec.WEIGHTS[a.ARMS.index(field)])
        counts[j] -= 2
        if idx in slots:
            counts[slots.index(idx)] += 2
        else:
            j = int(np.searchsorted(slots, idx))
            slots.insert(j, idx)
            counts.insert(j, 2)
    elif field == "support":
        row["HYP"]["positive"][1] += 1
        row["HYP"]["positive"][9] -= 1
    elif field == "ties":
        row["STTC"]["ties"][1][0][a.ARMS.index("AOq")] += 1
    elif field == "endpoints":
        row["endpoints"][a.CD]["11"]["opposite_drop"][0][4] += 1
    else:
        row["matched"][a.OTHER]["**"]["drop_new"]["repair"]["flips2"][1][0] += 1
    with pytest.raises(ValueError):
        a.check_public(report)


@pytest.fixture(scope="module")
def data():
    doc = a._read("ao_pairs")
    a.check_public(doc)
    assert not any(np.any(f[t]["ties"]) for f in doc["folds"] for t in a.TYPES)
    return doc


def _pair(field):
    return [float(x) for x in field.split(" / ")]


def test_report_tables(data):
    text = (PUBLIC/"ao_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in text.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [7, 5, 7, 7, 7, 6]
    folds = data["folds"]
    for j, c in enumerate(a.FOCUS):
        def totals(k, **kw):
            return sum(a.summary(data, c, k, **kw)["net"])

        row, _, drops, history, supports = (t[j] if len(t) == 7 else None for t in tables[:5])
        d = a.summary(data, c, "drop_r")
        assert int(row[1]) == sum(d["pairs"])
        assert list(map(int, row[2:7])) == [totals(k) for k in ("AO", "AOshift", "AOsort", "AOr", "AOq")]
        assert _pair(row[7]) == [sum(d[k]) for k in ("fixed", "added")]
        assert int(row[8]) == sum(d["net"]) and float(row[9]) == round(d["delta"]*1e6, 2)
        assert list(map(int, drops[1:])) == [totals(k) for k in
            ("restore", "extra", "an_drop", "same_drop", "opposite_drop", "only_drop")]
        assert list(map(int, history[1:5])) == [
            totals("AO", flips={"AC": int(b), "ALsame": int(e)}) for b, e in a.STRATA]
        assert list(map(int, history[5:])) == [
            totals(k, flips=mask) for k in ("ao_new", "drop_new") for mask in ({}, {"AOshift": 0, "AOsort": 0})]
        assert int(supports[1]) == sum(a.summary(data, c, support="11")["pairs"])
        assert list(map(int, supports[2:4])) == [totals(k, support="11") for k in ("AO", "drop_r")]
        ends = np.sum([f["endpoints"][c]["**"]["drop_r"] for f in folds], 0)
        np.testing.assert_array_equal([_pair(x) for x in supports[4:]], sum(d["net"])-ends[:, [7, 6]]/2)
    for row, c in zip(tables[1], (*a.FOCUS[2:6], a.HY), strict=True):
        assert int(row[1]) == a.summary(data, c)["pairs"][4]
        assert list(map(int, row[2:])) == [a.summary(data, c, k)["net"][4] for k in
            ("AN", "AO", "both", "undo_an", "extra_an", "direct", "drop_r")]
    for j, row in enumerate(tables[-1]):
        route = ("AO", "drop_r")[j//3]
        side = ("repair", "loss", "bracket")[j % 3]
        rows = [f["matched"][a.CD]["**"][route][side] for f in folds]
        n = sum(m["n"] for m in rows)
        assert _pair(row[2]) == [sum(m["eligible"] for m in rows), n]
        assert int(row[3]) == sum(m["negatives"][2] for m in rows)
        gaps = np.sum([m["sums"] for m in rows], 0)*1000/n
        flips = np.sum([m["flips2"] for m in rows], 0)/2
        cols = [a.COLUMNS[route].index(k) for k in ("AL", "AOshift", "AOsort", "AOr", "AN", "ANq")]
        expected = np.vstack([gaps[:, 0], gaps[:, 1]-gaps[:, 0], flips[:, cols].T])
        np.testing.assert_array_equal([[0, 0] if x == "—" else _pair(x) for x in row[4:]], expected.round(3))


def test_fold_reversal_support_and_independent_ledger_checks(data):
    def net(c, k, **kw):
        return np.array(a.summary(data, c, k, **kw)["net"])

    assert net(a.CD, "drop_r").tolist() == [-119, -48, -70, -193, -110]
    assert net(a.CD, "drop_r", support="11").tolist() == [-124, -40, -28, -216, -110]
    assert [net(a.HY, "AO", support=s).sum() for s in a.STRATA] == [-1, 160, -58, -58]
    assert [net(a.HY, r, flips={"ANflat": 1})[4] for r in ("AN", "undo_an", "both")] == [-578, 436, -142]
    assert [net(a.HY, r, support="11")[4] for r in ("direct", "undo_an", "extra_an")] == [750, 395, 355]
    assert [net(a.CD, k, support="11").sum() for k in ("same_drop", "opposite_drop", "only_drop")] == [-31, -82, -405]
    assert [sum(net(a.CD, k, flips={"AN": v, "ANq": v}).sum() for v in (0, 1))
            for k in ("restore", "extra")] == [-376, -51]
    for c in a.FOCUS:
        for k in ("AO", "drop_r", "direct", "drop_new"):
            np.testing.assert_array_equal(net(c, k), sum(net(c, k, support=s) for s in a.STRATA))
            if c == a.HY:
                np.testing.assert_array_equal(net(c, k), net(a.CD, k)+net(a.OTHER, k))
    for c, bound, value in ((a.CD, 6, -156), (a.OTHER, 7, 607)):
        effect = sum(f["endpoints"][c]["11"]["drop_r"][0][bound] for f in data["folds"])/2
        assert net(c, "drop_r", support="11").sum()-effect == value
