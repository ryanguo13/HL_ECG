"""Synthetic AP ranking checks and independent public report reconstruction."""

import numpy as np
import pytest

from scripts.next_hl import ap_pairs as a
from scripts.next_hl.split import PUBLIC


def test_same_half_layers_with_ties_at_each_arm_and_both_aj_cutoffs():
    # All 3^5 ranking patterns for AL, AO, AP and their R deletions.
    labels = np.zeros((3**5+2, 5), bool)
    labels[:2, 3:] = labels[2:, 0] = True
    raw = np.zeros((len(a.ARMS), len(labels)))
    names = ("AL", "AO", "AP", "AOq", "APq")
    raw[[a.ARMS.index(k) for k in names], 2:] = np.indices((3,)*5).reshape(5, -1)-1
    prob = np.full((3, len(labels)), .5)
    prob[1, :2] = [.05, .0501]
    prob[2, 2::3] = .5001
    beats = np.arange(len(labels)) % 2 + 4
    panel, events, kind = a._panel(labels, raw, "HYP", beats, prob)
    assert kind[:2].tolist() == [17, 9]
    assert panel["ties"][1][0][a.ARMS.index("AP")] == 162
    for support in a.STRATA:
        for tiny in (True, False):
            sel = np.where(labels[:, 4], a._select("001", support[0], tiny)[kind],
                           a._select("000", support[1], tiny)[kind])
            sides = a._endpoints(events, sel)[0]
            subset = (beats[2:] == 4+int(support[1])) & (not tiny or prob[2, 2:] <= .5)
            if tiny and support[0] == "1":
                subset[:] = False
            data = raw[:, 2:][:, subset]
            al, ao, ap, oq, pq = (np.concatenate((x > 0, x >= 0)).astype(int)
                                   for x in data[[a.ARMS.index(k) for k in names]])
            old, new = ao-oq, ap-pq
            expect = dict(AO=al-ao, AP=al-ap, both=(al-ao)*(ao == ap),
                          ao_only=(al-ao)*(ap == al), ap_only=(al-ap)*(ao == al),
                          undo=(ao-ap)*(ap == al), direct=ao-ap, drop_r=new,
                          same_drop=new*(ao == ap)*(oq == pq), only_drop=new*(old == 0),
                          opposite_drop=new*(ao == pq)*(oq == ap))
            for key, delta in expect.items():
                r = a.summary({"folds": [{"HYP": panel}]}, a.CD, key, support=support, tiny=tiny)
                counts = [int((delta == sign).sum()) for sign in (1, -1)]
                assert r["pairs"] == [int(subset.sum())]
                assert [2*r["fixed"][0], 2*r["added"][0]] == counts
                if key in sides:
                    assert all(side[4:6] == counts for side in sides[key])


@pytest.mark.parametrize("bad", [np.nan, -1, 3.5])
def test_bad_support_rejected(bad):
    with pytest.raises(ValueError, match="beat counts"):
        a._panel(np.ones((2, 5), bool), np.zeros((len(a.ARMS), 2)), "HYP", np.array([5, bad]),
                 np.zeros((3, 2)))


@pytest.mark.parametrize("key,sign", [("repair", -1), ("loss", 1)])
def test_matched_ap_only_and_new_restrict_both_sides(key, sign):
    labels = np.zeros((7, 5), bool)
    labels[:, 1] = labels[0, 2] = labels[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, 1.3, 1.4], (len(a.ARMS), 1))
    gap[1, 1] *= -1
    oi, ni = [a.COLUMNS["AP"].index(k) for k in ("AO", "AN")]
    gap[oi, 3] = gap[ni, 4] = 0
    use = np.ones(len(labels), bool)
    use[5] = False

    def take(route):
        assert a.COLUMNS[route] == a.COLUMNS["AP"]
        return a.ak_pairs._matched(labels, -gap, 2, use, a.START[route])[key]

    assert take("AP")["sums"][1][0] == sign*1.1
    assert take("ap_only")["sums"][1][0] == sign*1.2
    assert take("ap_only")["flips2"][1][ni] == 1
    assert take("new")["sums"][1][0] == sign*1.4
    gap[0, 6] = sign*2
    assert take("new")["n"] == 1
    gap[0, 6] = sign*2.01
    assert take("new")["eligible"] == 1 and take("new")["n"] == 0
    gap[oi, 1] *= -1
    assert take("ap_only")["eligible"] == 0 and take("AP")["n"] == 1


@pytest.mark.parametrize("field", ["AOshift", "APabs", "ties", "tiny", "beats", "shared", "ends", "matches"])
def test_public_drift_rejected(field):
    doc = a._read("ap_pairs")
    row = doc["folds"][0]
    if field in a.ARMS:
        slots, counts = row["HYP"]["rank2"]
        j = int(np.argmax(counts))
        idx = slots[j] ^ int(a.WEIGHTS[a.ARMS.index(field)])
        counts[j] -= 2
        if idx in slots:
            counts[slots.index(idx)] += 2
        else:
            j = int(np.searchsorted(slots, idx))
            slots.insert(j, idx)
            counts.insert(j, 2)
    elif field == "ties":
        row["STTC"]["ties"][1][0][a.ARMS.index("APr")] += 1
    elif field in ("tiny", "beats"):
        row["HYP"]["positive"][25] -= 1
        row["HYP"]["positive"][9 if field == "tiny" else 17] += 1
    elif field == "shared":
        row["shared"][a.CD][0][1][1] = 100000
    elif field == "ends":
        row["endpoints"][a.CD]["ap_only"][1][4] += 1
    else:
        row["matched"][a.CD]["ao_only"]["repair"]["flips2"][1][0] += 1
    with pytest.raises(ValueError):
        a.check_public(doc)


@pytest.fixture(scope="module")
def data():
    doc = a._read("ap_pairs")
    a.check_public(doc)
    assert not any(np.any(f[t]["ties"]) for f in doc["folds"] for t in a.TYPES)
    return doc


def _pair(field):
    return [float(x) for x in field.split(" / ")]


def test_all_report_tables(data):
    text = (PUBLIC/"ap_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in text.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [5, 6, 7, 7, 4, 7]
    folds = data["folds"]

    def get(c, k, **kw):
        return a.summary(data, c, k, support="11", **kw)

    def totals(c, keys, start=0, **kw):
        return [sum(get(c, k, **kw)["net"][start:]) for k in keys]

    for i, row in enumerate(tables[0]):
        panel = folds[i]["HYP"]
        sizes = a._counts(panel, a._select("001", "1", False), a._select("0**", "1", False))
        assert int(row[0]) == i and list(map(int, row[1].split(" × "))) == sizes
        assert int(row[2]) == sizes[0]*sizes[1]
        assert [int(row[j]) for j in (3, 4, 8)] == [get(a.CD, k)["net"][i] for k in ("AO", "AP", "direct")]
        for j, k in enumerate(("both", "ao_only", "ap_only"), 5):
            assert _pair(row[j]) == [get(a.CD, k)[v][i] for v in ("fixed", "added")]
    keys = ("AO", "AP", "both", "ao_only", "ap_only", "direct", "new", "unseen")
    for j, row in enumerate(tables[1]):
        c = (a.CD, "HYP_001_norm", "HYP_001_rest")[j//2]
        tiny = bool(j % 2)
        assert int(row[2]) == sum(get(c, "AP", tiny=tiny)["pairs"][3:])
        assert list(map(int, row[3:])) == totals(c, keys, 3, tiny=tiny)
    for j, c in enumerate(a.FOCUS):
        row = tables[2][j]
        assert int(row[1]) == sum(get(c, "AP")["pairs"])
        assert list(map(int, row[2:-1])) == totals(c, keys)
        assert float(row[-1]) == round(get(c, "AP")["delta"]*1e6, 2)
        assert list(map(int, tables[3][j][1:])) == totals(
            c, ("ao_drop_r", "drop_r", "same_drop", "opposite_drop", "only_drop", "ao_drop_q", "drop_q"))
    for row, k in zip(tables[4], ("ao_only", "ap_only", "AP", "AP"), strict=True):
        assert list(map(int, row[3:])) == [totals(a.CD, [k], 3, flips={row[1]: int(x), row[2]: int(y)})[0]
                                          for x, y in a.STRATA]
    for j, row in enumerate(tables[5]):
        route = ("ao_only", "ap_only", "new", "ap_only")[j//2]
        side = "bracket" if j == 6 else ("repair", "loss")[j % 2]
        rows = [f["matched"][a.CD][route][side] for f in folds[3:]]
        n = sum(m["n"] for m in rows)
        assert _pair(row[2]) == [sum(m["eligible"] for m in rows), n]
        assert int(row[3]) == sum(m["negatives"][2] for m in rows)
        gaps = np.sum([m["sums"] for m in rows], 0)*1000/n
        flips = np.sum([m["flips2"] for m in rows], 0)/2
        cols = [a.COLUMNS[route].index(k) for k in ("AOshift", "AOsort", "APabs", "APsort")]
        expected = np.vstack([gaps[:, 0], gaps[:, 1]-gaps[:, 0], flips[:, cols].T])
        np.testing.assert_array_equal([_pair(x) for x in row[4:]], expected.round(3))


def test_shared_endpoints_and_loss_decomposition(data):
    def net(c, k, support="11"):
        return np.array(a.summary(data, c, k, support=support)["net"])

    for c in a.FOCUS:
        for k in ("AO", "AP", "direct", "new", "drop_r"):
            np.testing.assert_array_equal(net(c, k, "**"), sum(net(c, k, s) for s in a.STRATA))
        np.testing.assert_array_equal(net(c, "direct"), net(c, "ap_only")-net(c, "ao_only"))
        np.testing.assert_array_equal(net(c, "AP"), net(c, "both")+net(c, "ap_only"))
    assert net(a.CD, "AP").tolist() == [144, 85, -5, -137, -143]
    assert net(a.CD, "drop_r").tolist() == [-62, -122, -37, 74, -2]
    assert net(a.CD, "exclusive")[3:].sum() == -8
    late = data["folds"][3:]
    shared = np.sum([row["shared"][a.CD][1] for row in late], 0)
    np.testing.assert_array_equal(shared[:, :4], [[58, 6, 24, 14], [97, 1, 61, 27]])
    direct = net(a.CD, "direct")[3:]
    ends = np.sum([row["endpoints"][a.CD]["direct"] for row in late], 0)
    np.testing.assert_array_equal(direct.sum()-ends[:, 6]/2, [-447, -623])
