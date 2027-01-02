"""AQ half-pair accounting, matching and reconstruction without private inputs."""

from functools import lru_cache
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import aq_pairs as a
from scripts.next_hl.split import PUBLIC


def test_joint_layers_support_cutoffs_and_actual_deletions():
    # All three possible ranks in each of the four heads and three R deletions.
    names = (*a.HEADS, "AOq", "APq", "AQq")
    x = np.array(list(product((-1, 0, 1), repeat=len(names)))).T
    y = np.zeros((x.shape[1]+2, 5), bool)
    y[:2, 3:] = y[2:, 0] = True
    raw = np.zeros((len(a.ARMS), len(y)))
    raw[[a.ARMS.index(k) for k in names], 2:] = x
    prob = np.full((3, len(y)), .5)
    prob[1, :2] = [.05, .0501]
    prob[2, 2::4] = .5001
    beats = 4+np.arange(len(y)) % 2
    panel, events, kind = a._panel(y, raw, "HYP", beats, prob)
    assert kind[:2].tolist() == [17, 9]
    assert panel["ties"][1][0][a.ARMS.index("AQ")] == 2*3**6
    assert panel["rank2"][0][-1] > 2**31
    report = {"folds": [{"HYP": panel}]}
    for support, tiny in product(a.STRATA, (True, False)):
        _, p, n = a._selectors(a.CD, support, tiny)
        use = np.where(y[:, 4], p[kind], n[kind])
        ends, _ = a._endpoints(events, use)
        subset = (beats[2:] == 4+int(support[1])) & (not tiny or prob[2, 2:] <= .5)
        if tiny and support[0] == "1":
            subset[:] = False
        d = x[:, subset]
        al, ao, ap, aq, oq, pq, qq = np.hstack((d > 0, d >= 0)).astype(int)
        expected = dict(AO=al-ao, AP=al-ap, AQ=al-aq, ao_ap=ao-ap, ao_aq=ao-aq, ap_aq=ap-aq,
                        ao_drop_r=ao-oq, ap_drop_r=ap-pq, aq_drop_r=aq-qq)
        code = 4*(ao != al)+2*(ap != al)+(aq != al)
        expected.update({k: (2*al-1)*(code == int(k, 2)) for k in a.PATTERNS})
        for route, change in expected.items():
            row = a.summary(report, a.CD, route, support=support, tiny=tiny)
            count = [int((change == sign).sum()) for sign in (1, -1)]
            assert row["pairs"] == [int(subset.sum())]
            assert [2*row["fixed"][0], 2*row["added"][0]] == count
            assert all(side[4:6] == count for side in ends[route])
            assert (row["delta"] is None) == (not subset.any())


@pytest.mark.parametrize("value", [np.nan, -1, 4.5])
def test_invalid_beat_counts(value):
    with pytest.raises(ValueError, match="beat counts"):
        a._panel(np.ones((2, 5), bool), np.zeros((len(a.ARMS), 2)), "HYP",
                 np.array([5, value]), np.zeros((3, 2)))


@pytest.mark.parametrize("code", a.MATCH)
@pytest.mark.parametrize("suffix,sign", [("repair", -1), ("loss", 1)])
def test_matches_require_exact_four_head_pattern_and_controls(code, suffix, sign):
    y = np.zeros((8, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    # The closest control has different labels. Next are tied, wrong pattern,
    # unsupported, exact 2:1 ratio, and one strict opposite-side bracket.
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, 1.3, 2., -1.1], (len(a.COLUMNS), 1))
    gap[1:4, 1] *= [1-2*int(k) for k in code]
    gap[2, 3] = 0
    gap[1:4, 4] *= -1
    gap[4, 6] = 0  # Unselected head may tie, counting as half a flip.
    use = np.ones(len(y), bool)
    use[5] = False
    key = code+"_"+suffix
    rows = a._matched(y, -gap, 2, use)
    row = rows[key]
    assert row["eligible"] == row["n"] == 1
    assert np.asarray(row["sums"])[:, 0].tolist() == [sign, 2*sign]
    assert row["flips2"][0][1:4] == [2*int(k) for k in code]
    assert row["flips2"][1][:5] == [0, 0, 0, 0, 1]
    assert rows["bracket"]["n"] == 1
    gap[0, 6] = sign*2.01
    row = a._matched(y, -gap, 2, use)[key]
    assert row["eligible"] == 1 and row["n"] == 0
    gap[3, 1] = 0
    assert a._matched(y, -gap, 2, use)[key]["eligible"] == 0


@pytest.mark.parametrize("field", ["APabs", "AQflat", "ties", "support", "shared", "ends", "match"])
def test_public_drift_rejected(field):
    doc = a._read("aq_pairs")
    row = doc["folds"][0]
    if field in a.ARMS:
        slots, counts = row["HYP"]["rank2"]
        j = int(np.argmax(counts))
        change = slots[j] ^ int(a.BIT[field])
        counts[j] -= 2
        if change in slots:
            counts[slots.index(change)] += 2
        else:
            j = int(np.searchsorted(slots, change))
            slots.insert(j, change)
            counts.insert(j, 2)
    elif field == "ties":
        row["STTC"]["ties"][1][0][a.ARMS.index("AQr")] += 1
    elif field == "support":
        row["HYP"]["positive"][25] -= 1
        row["HYP"]["positive"][9] += 1
    elif field == "shared":
        row["shared"][a.CD][0][1][1] = 100000
    elif field == "ends":
        row["endpoints"][a.CD]["100"][0][4] += 1
    else:
        row["matched"][a.CD]["011_repair"]["flips2"][0][2] += 1
    with pytest.raises(ValueError):
        a.check_public(doc)


@pytest.fixture(scope="module")
def doc():
    report = a._read("aq_pairs")
    a.check_public(report)
    assert not any(np.any(f[t]["ties"]) for f in report["folds"] for t in a.TYPES)
    return report


def _pair(field):
    return [float(x) for x in field.split(" / ")]


def test_all_report_tables(doc):
    text = (PUBLIC/"aq_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in text.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [5, 5, 6, 7, 5, 7, 8, 9]
    folds = doc["folds"]

    @lru_cache(None)
    def get(key, cell=a.CD, support="11", tiny=False):
        return a.summary(doc, cell, key, support=support, tiny=tiny)

    def total(keys, cell, start=0, **kw):
        return [sum(get(k, cell, **kw)["net"][start:]) for k in keys]

    for i, row in enumerate(tables[0]):
        _, p, n = a._selectors(a.CD, "11", False)
        sizes = a._counts(folds[i]["HYP"], p, n)
        assert int(row[0]) == i and list(map(int, row[1].split(" × "))) == sizes
        assert int(row[2]) == sizes[0]*sizes[1]
        for field, key in zip(row[3:], ("100", "011", "101", "110", "010", "001", "111"), strict=True):
            assert _pair(field) == [get(key)[v][i] for v in ("fixed", "added")]
        row = tables[1][i]
        assert int(row[0]) == i
        assert list(map(int, row[1:6])) == [get(k)["net"][i] for k in ("AO", "AP", "AQ", "ao_ap", "ao_aq")]
        ends = np.asarray(folds[i]["endpoints"][a.CD]["ao_aq"])
        assert list(map(int, row[6:8])) == ends[:, 0].tolist()
        np.testing.assert_array_equal([_pair(s) for s in row[8:]], ends[:, 6:]/2)
    for i, row in enumerate(tables[2]):
        cell = (a.CD, "HYP_001_norm", "HYP_001_rest")[i//2]
        tiny = bool(i % 2)
        assert int(row[2]) == sum(get("AQ", cell, tiny=tiny)["pairs"][3:])
        keys = ("100", "011", "010", "001", "ao_ap", "ao_aq", "aq_drop_q")
        assert list(map(int, row[3:])) == total(keys, cell, 3, tiny=tiny)
    for i, cell in enumerate(a.FOCUS):
        row = tables[3][i]
        assert int(row[1]) == sum(get("AQ", cell)["pairs"])
        keys = ("AO", "AP", "AQ", "100", "011", "010", "001", "ao_aq")
        assert list(map(int, row[2:-1])) == total(keys, cell)
        assert float(row[-1]) == round(get("AQ", cell)["delta"]*1e6, 2)
        assert list(map(int, tables[5][i][1:])) == total(a.DELETIONS, cell)
    for row, support in zip(tables[4], (*a.STRATA, "**"), strict=True):
        assert int(row[1]) == sum(get("AQ", a.CD, support)["pairs"])
        keys = ("AO", "AP", "AQ", "AQr", "AQq", "aq_drop_q", "aq_drop_r")
        assert list(map(int, row[2:])) == total(keys, a.CD, support=support)
    for key, x, y, *fields in tables[6]:
        assert list(map(int, fields)) == [
            sum(a.summary(doc, a.CD, key, flips={x: int(b), y: int(c)})["net"][3:])
            for b, c in a.STRATA]
    for i, row in enumerate(tables[7]):
        key = "bracket" if i == 8 else a.MATCH[i//2]+("_repair", "_loss")[i % 2]
        matches = [f["matched"][a.CD][key] for f in folds[3:]]
        n = sum(m["n"] for m in matches)
        assert _pair(row[2]) == [sum(m["eligible"] for m in matches), n]
        assert int(row[3]) == sum(m["negatives"][2] for m in matches)
        gaps = np.sum([m["sums"] for m in matches], 0)*1000/n
        flips = np.sum([m["flips2"] for m in matches], 0)/2
        idx = [a.COLUMNS.index(k) for k in ("AOshift", "AOsort")]
        expected = np.vstack([gaps[:, 0], (gaps[:, 1:4]-gaps[:, :1]).T, flips[:, idx].T])
        np.testing.assert_array_equal([_pair(x) for x in row[4:]], expected.round(3))


def test_overlap_decomposition_and_shared_extremes(doc):
    for cell in a.FOCUS:
        def net(key, support="11"):
            return np.array(a.summary(doc, cell, key, support=support)["net"])

        joint = net("011")-net("100")
        np.testing.assert_array_equal(net("ao_aq"), joint+net("001")-net("110"))
        np.testing.assert_array_equal(net("ao_ap"), joint+net("010")-net("101"))
        np.testing.assert_array_equal(net("aq_drop_q", "**"), sum(net("aq_drop_q", s) for s in a.STRATA))
    late = doc["folds"][3:]
    shared = np.sum([f["shared"][a.CD][0] for f in late], 0)
    np.testing.assert_array_equal(shared[:, :4], [[47, 3, 21, 9], [56, 0, 41, 11]])
    ends = np.sum([f["endpoints"][a.CD]["ao_aq"] for f in late], 0)
    direct = sum(a.summary(doc, a.CD, "ao_aq")["net"][3:])
    np.testing.assert_array_equal(direct-ends[:, 6]/2, [-523, -723])
