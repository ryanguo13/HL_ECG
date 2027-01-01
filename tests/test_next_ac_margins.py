"""AC direct margin audit, using synthetic rows and only public fit aggregates."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from scripts.next_hl import ac_margins as m


@pytest.mark.parametrize("name", m.ARMS)
def test_axis_pairs_follow_component_major_layout_and_deletions(name):
    rng = np.random.default_rng(2026)
    width = m.cross_design.width(name)
    x, w = rng.normal(size=(4, width)), rng.normal(size=width)
    expected = np.zeros((4, 5))
    d = 384 if name in ("ACdiag", "AC") else 0
    for j in range(width):
        k = 0 if j < d else 1 + ((j-d)//6) % 4
        expected[:, k] += x[:, j]*w[j]
    actual = m._extra(name, x, w)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(actual.sum(1), x @ w, atol=1e-12)
    with pytest.raises(ValueError):
        m._extra(name, x, np.r_[w, 1.])


def test_aligned_half_ties_and_near_boundary():
    y = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    start = np.array([0., .02, 2., 0., .02, -.03, 2.])
    end = np.array([0., 0., -2., 0., -2., 1., 2.])
    terms = np.zeros((len(y), 6))
    terms[:, 0], terms[:, 4] = -start, end
    expected = np.zeros((2, 4, 9))
    for p in np.flatnonzero(y):
        for n in np.flatnonzero(~y):
            a, b = start[p]-start[n], end[p]-end[n]
            for u, v in ((a <= 0, b <= 0), (a < 0, b < 0)):
                j = 2*int(u) + int(v)
                expected[:1+int(abs(a) <= .02), j] += .5*np.r_[1., a, terms[p]-terms[n], b]
    np.testing.assert_allclose(m._margins(y, start, end, terms), expected, atol=1e-14)
    with pytest.raises(AssertionError):
        m._margins(y, start, end, -terms)
    with pytest.raises(ValueError):
        m._margins(y.astype(int), start, end, terms)


def _exhaustive(y, start, terms):
    """Count pair wins on the complete set of subsets, then walk every permutation."""
    n = terms.shape[1]
    bits = 1 << np.arange(n)
    table = (np.arange(2**n)[:, None] & bits) != 0
    scores = start + table @ terms.T
    raw = scores[:, y, None]-scores[:, None, ~y]
    hits = ((raw > 0) + .5*(raw == 0)).sum((1, 2))
    totals = np.zeros(n)
    orders = list(permutations(range(n)))
    for order in orders:
        mask = 0
        for j in order:
            totals[j] += hits[mask | bits[j]]-hits[mask]
            mask |= bits[j]
    return totals/len(orders)


def test_direct_order_averages_and_fixed_removal_can_reverse_sign():
    y = np.array([1, 0, 0], bool)
    start = np.array([0., -1., -3.])
    d = np.zeros((3, 10))
    d[0] = [-2., -1., 2., -1., -2., -1., 2., -1., 1., 1.]
    end = start+d.sum(1)
    margins, v = m._contrast(y, start, end, d, d[:, 6:].sum(1))
    # Here the saved reference already gets both right. The final C block adds
    # three raw units to this positive, and the other terms lose five units.
    assert v[0] == 2 and v[1] == -1 and v[2] == 1
    assert margins[0, 1, 0] == 1
    for sl, a in ((slice(3, 9), np.column_stack((d[:, :5].sum(1), d[:, 5:]))),
                  (slice(9, None), np.column_stack((d[:, :6], d[:, 6:].sum(1))))):
        np.testing.assert_allclose(v[sl], _exhaustive(y, start, a), atol=1e-13)


def test_public_deletions_rebuild_all_groups_and_margins():
    data, cases = m._read("ac_margins"), m._read("cross_cases")
    assert data["split"] == "fit" and data["n"] == 17072 and data["folds"] == list(range(5))
    assert data["refs"] == list(m.REFS) and data["states"] == list(m.STATES)
    assert data["grid"] == [10, 10] and data["near_limit"] == .02
    assert data["six"] == ["old", "D", "C1", "C2", "C3", "C4"]
    assert data["seven"] == [*m.OLD, "D", "C"]
    assert len(data["checks"]) == 5 and sum(r["missing"] for r in data["checks"]) == 26
    assert max(max(r["errors"].values()) for r in data["checks"]) < 2e-10
    assert set(data["groups"]) == set(m.GROUPS)
    for g, records in data["groups"].items():
        pp, nn = m.VIEWS[m.GROUPS[g]]
        for fold, cell, published in zip(records, data["cells"], cases["groups"][g]["patterns"], strict=True):
            assert tuple(fold) == m.REFS and set(cell) == set(m.CELLS)
            totals = sum(np.asarray(cell[p+"/"+n]) for p in pp for n in nn)
            all_means = []
            for j, name in enumerate(m.REFS):
                row = fold[name]
                counts = np.zeros(4)
                for bits, mass in published["rank2"].items():
                    state = [int(bits[cases["models"].index(k)]) for k in (name, "AC")]
                    counts[2*state[0]+state[1]] += mass/2
                assert row["pairs"] == counts.sum() and row["net"] == counts[2]-counts[1]
                np.testing.assert_allclose(totals[j], [row["pairs"], row["net"], row["fixed"], *row["six"]],
                                           rtol=0, atol=4.6e-7)
                for width, path in ((6, "six"), (7, "seven")):
                    assert len(row[path]) == width
                    assert sum(row[path]) == pytest.approx(row["net"], abs=3.6e-7)
                full, near = row["margins"]
                np.testing.assert_array_equal(counts, [v[0] for v in full])
                all_means.append(np.average(np.asarray(full)[:, 1:], axis=0, weights=counts))
                for state, (rec, near_rec) in enumerate(zip(full, near, strict=True)):
                    assert 0 <= near_rec[0] <= rec[0]
                    for values in (rec, near_rec):
                        if values[0] == 0:
                            assert values == [0]
                        else:
                            assert len(values) == 9
                            assert sum(values[1:-1]) == pytest.approx(values[-1], abs=4.1e-10)
                            assert values[1] * (-1 if state >= 2 else 1) >= 0
                            assert values[-1] * (-1 if state % 2 else 1) >= 0
                    if near_rec[0]:
                        assert abs(near_rec[1]) <= .02
            off, diag, cross = all_means
            np.testing.assert_allclose([diag[-1], cross[-1]], off[-1], rtol=0, atol=1.1e-10)
            # ACdiag has no C, ACcross has no D. Across all pairs in the same
            # fold the corresponding new terms must equal AC relative to off.
            np.testing.assert_allclose(diag[3:7], off[3:7], rtol=0, atol=1.1e-10)
            assert cross[2] == pytest.approx(off[2], abs=1.1e-10)


def test_public_focus_folds_and_registered_deletion_directions():
    groups = m._read("ac_margins")["groups"]
    gains = {g: np.array([[r[k]["net"] for k in m.REFS] for r in rows]) for g, rows in groups.items()}
    np.testing.assert_array_equal(gains["MI"].sum(0), [12236, 9772, 1598])
    np.testing.assert_array_equal(gains["MI_only"].sum(0), [6383, 4415, 1108])
    np.testing.assert_array_equal(gains["MI_norm"].sum(0), [1259, 1701, -224])
    assert np.flatnonzero(gains["MI"][:, 1] < 0).tolist() == [2]
    norm = np.array([r["ACoff"]["net"]/r["ACoff"]["pairs"] for r in groups["MI_norm"]])
    assert norm.mean() > 0 and np.delete(norm, 1).mean() < 0


def test_report_tables_agree_with_aggregate_rows():
    groups = m._read("ac_margins")["groups"]
    report = Path(__file__).resolve().parents[1] / "arena/next/ac_margins.md"
    tables = []
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.startswith("| ---"):
            tables.append([])
        elif line.startswith("| ") and tables and line.split("|")[2].strip()[0] in "+−0123456789":
            tables[-1].append([float(v.replace(",", "").replace("−", "-")) for v in line.split("|")[2:-1]])
    fixed, allocated, margins, folds = tables
    order = ["MI", "MI_only", "MI_only_HYP_neg", "MI_norm", "MI_other_rest"]
    for key, both, paths in zip(order, fixed, allocated, strict=True):
        rows = groups[key]
        expected = [sum(r[k][f] for r in rows) for k in reversed(m.REFS) for f in ("fixed", "net")]
        np.testing.assert_array_equal(both, expected)
        terms = np.sum([r["ACoff"]["six"] for r in rows], axis=0)
        np.testing.assert_allclose(paths, np.r_[terms, expected[-1]], rtol=0, atol=.050001)
    near = np.asarray(groups["MI"][2]["ACdiag"]["margins"][1])
    np.testing.assert_allclose(margins, near[[0, 2, 1, 3]] * [1, *([1000]*8)], rtol=0, atol=.005001)
    for row, entry in zip(folds, groups["MI_norm"], strict=True):
        v = entry["ACoff"]
        near = v["margins"][1][2][0] - v["margins"][1][1][0]
        assert row[:4] == [v["pairs"], near, v["net"]-near, v["net"]]
        assert row[-1] == pytest.approx(1e6*v["net"]/v["pairs"], abs=.005001)
