"""Forward/reverse half-ranks, matched controls and the public grouped-fit report."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ah_pairs as a
from scripts.next_hl.split import PUBLIC


def test_shared_half_layers_include_partial_ties_and_recover_direction():
    strict = np.array(list(product((-1, 1), repeat=9)))
    raw = np.vstack([strict, strict * (np.arange(9) % 2), np.zeros(9)])
    labels = np.zeros((len(raw), 5), bool)
    labels[:, 1] = labels[:-1, 2] = labels[:-1, 3] = labels[-1, 4] = True
    panel = a.ag_pairs._panel(labels, raw.T, "STTC")[0]
    h = a.ag_pairs._dense(panel)
    ordered = a._projection(h, [6, 0, 1, 2])
    expected = np.zeros(16, int)
    fixed = added = 0
    for row in raw[:-1]:
        for layer in (0, .5):
            ac, base, forward, reverse = (1-row[[6, 0, 1, 2]])/2 > layer
            expected[int(ac)*8 + int(base)*4 + int(forward)*2 + int(reverse)] += 1
            if ac == forward != base == reverse:
                fixed += int(base)
                added += int(not base)
    np.testing.assert_array_equal(ordered[5, 6], expected)
    assert ordered.sum() == 2*(len(raw)-1)
    r = {"folds": [{"STTC": panel}]}
    s = a.summary(r, "STTC_MI", "10***1**")
    assert s["fixed"] == [fixed/2] and s["added"] == [added/2]
    assert a.summary(r, "STTC_MI", "10******", "100")["delta"] is None
    with pytest.raises(ValueError):
        a.summary(r, "STTC_MI", "0*******")


@pytest.mark.parametrize("bits", a.DIRECTIONS)
@pytest.mark.parametrize("sign", [-1, 1])
def test_same_positive_exact_labels_strict_controls_and_ratio(bits, sign):
    y = np.zeros((7, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.repeat(np.array([0., 1., 1., 1.1, 1.25, 1.25, -1.])[:, None], len(a.ALL), axis=1)
    gap[1, 1:3] *= [1-2*int(b) for b in bits]
    gap[3, 4] = 0  # tied AHq is ineligible, row 2 differs only in NORM
    gap[5, 3] *= 2  # equally close, later in fit order
    gap[4, 7] = 0  # AGq is outside the current selection
    key = bits + ("_loss" if sign > 0 else "_repair")
    m = a._matched(y, -gap.T, "STTC_MI")[key]
    assert m["eligible"] == m["n"] == 1
    np.testing.assert_array_equal(m["sums"], gap[[1, 4], :7])
    assert m["flips2"][0][1:3] == [int(b)*2 for b in bits]
    gap[4:6, 0] = 2.01*sign
    assert a._matched(y, -gap.T, "STTC_MI")[key]["n"] == 0


def test_old_matching_ignores_new_heads_even_when_they_tie():
    labels = np.zeros((3, 5), bool)
    labels[:, 1] = labels[0, 2] = True
    gap = np.repeat(np.array([0., -1., -1.5])[:, None], len(a.ALL), axis=1)
    gap[1, 0] = 1.
    gap[1, 1] = gap[2, 2] = 0.
    m = a._matched(labels, -gap.T, "STTC_MI", True)["repair"]
    assert m["n"] == 1
    assert m["flips2"][0][:3] == [0, 1, 2]
    assert m["flips2"][1][:3] == [0, 0, 1]


def test_public_ranks_and_unstable_denominators():
    report = a._read("ah_pairs")
    a.check_public(report)
    assert not any(np.any(row[g]["ties"]) for g in a.TYPES for row in report["folds"])
    for p, diff, old in (("001", [133, -300, 15, 29, 53], -255),
                         ("011", [-89, -30, -21, -173, -52], 192)):
        f, r, back = [a.summary(report, "HYP_no_STTC", pat, p) for pat in
                      ("10******", "01******", "*****111")]
        np.testing.assert_array_equal(np.subtract(f["net"], r["net"]), diff)
        assert -sum(back["net"]) == old
        if p == "001":
            assert f["delta"] > r["delta"] and f["contribution"] < r["contribution"]


@pytest.mark.parametrize("field", ["slot", "mass", "ties", "direction", "history", "size"])
def test_public_rejects_changed_aggregates(field):
    report = a._read("ah_pairs")
    row = report["folds"][0]
    if field == "slot":
        row["HYP"]["rank2"][0][1] = row["HYP"]["rank2"][0][0]
    elif field == "mass":
        row["STTC"]["rank2"][1][0] += 1
    elif field == "ties":
        row["HYP"]["ties"][0][0][2] += 1
    elif field == "direction":
        row["matched"]["STTC_MI"]["10_loss"]["flips2"][0][2] += 1
    elif field == "history":
        row["history"]["HYP_no_STTC"]["repair"]["sums"][0][0] += 1
    else:
        row["matched"]["HYP"]["bracket"]["n"] = 100000
    with pytest.raises(ValueError):
        a.check_public(report)


def test_markdown_tables_reproduce_public_counts_and_fold_means():
    report = a._read("ah_pairs")
    md = (PUBLIC / "ah_pairs.md").read_text(encoding="utf8")
    tables = [[[s.replace(",", "").replace("−", "-") for s in line.strip("| ").split(" | ")]
               for line in t.splitlines()[2:]] for t in md.split("\n\n") if t.startswith("| ")]
    assert list(map(len, tables)) == [12, 4, 8, 14, 6]
    for i, g in enumerate(a.TASKS):
        for j, d in enumerate(a.DIRECTIONS):
            row = tables[0][3*i+j]
            v = a.summary(report, g, d+"******")
            assert row[1] == d
            assert list(map(int, row[2].split(" / "))) == [sum(v["fixed"]), sum(v["added"])]
            patterns = ["******", "***1**", "***0**", "1*****",
                        "*00***", "*01***", "*10***", "*11***"]
            assert list(map(int, row[3:])) == [sum(a.summary(report, g, d+k)["net"]) for k in patterns]
        f, r = [a.summary(report, g, d+"******") for d in ("10", "01")]
        row = tables[1][i]
        assert list(map(int, row[1].split(" / "))) == f["pairs"]
        assert int(row[2]) == sum(f["net"])-sum(r["net"])
        assert float(row[3]) == round(1e6*(f["delta"]-r["delta"]), 2)

    for i, g in enumerate(a.af_pairs.TYPES):
        prefix = a.GROUPS[g][1][0]
        for row in tables[2][4*i:4*i+4]:
            for j, n in enumerate(("00", "01", "10", "11", "**")):
                f, r = [a.summary(report, g, d+"******", prefix+row[1], prefix+n)
                        for d in ("10", "01")]
                assert int(row[j+2]) == sum(f["net"])-sum(r["net"])
            assert list(map(float, row[-2:])) == [round(1e6*(f[k]-r[k]), 2)
                                                  for k in ("delta", "contribution")]
        for table, field in zip(tables[3:], ("matched", "history"), strict=True):
            keys = list(report["folds"][0][field][g])
            for j, key in enumerate(keys):
                row = table[i*len(keys)+j]
                m = [fold[field][g][key] for fold in report["folds"]]
                n = sum(z["n"] for z in m)
                assert list(map(int, row[2].split(" / "))) == [sum(z["eligible"] for z in m), n]
                flips = np.sum([z["flips2"] for z in m], 0)/2
                if field == "matched":
                    gaps = np.sum([z["sums"] for z in m], 0)*1000/n
                    expected = np.array([gaps[:, 0], gaps[:, 1]-gaps[:, 0], gaps[:, 2]-gaps[:, 0]])
                    assert int(row[6]) == flips[0, 3]
                else:
                    expected = flips[:, 1:4].T
                np.testing.assert_array_equal([list(map(float, x.split(" / "))) for x in row[3:6]],
                                              expected.round(3))
