"""Check the AP review independently against both grouped releases."""
from pathlib import Path

import numpy as np
import pytest

from scripts.next_hl import ap_threshold as a
from scripts.next_hl.order_ledger import _read


def net(x):
    return x[-2] - x[-1]


@pytest.fixture(scope="module")
def rows():
    return _read("ap_threshold")["folds"]


def test_equal_scores_and_cut_equality():
    pos = np.array([True, False, False])
    neg = ~pos
    x = np.array([[.5], [.5], [.6]])
    z = np.array([[.6], [.5], [.6]])
    scores = {k: x for k in (a.BASE, "AO", "APq", "APr", "AC", "ALsame", "AJ")}
    scores["AP"] = z
    r = a._panel(scores, scores, {k: [.5] for k in scores}, 0, pos, neg, np.array([5, 4, 5]), pos, None)
    assert r["corners"]["full"] == [[1, 1], [0, 1], [1, 1], [0, 1]]
    assert r["both"]["full"]["counts"] == [.5, 0]
    assert r["all"]["change"]["decisions"][1] == [2, 1, 0]
    assert r["both"]["full"]["best"]["remaining"] == 0


@pytest.mark.parametrize("i", range(5))
def test_folds_and_extrema(rows, i):
    r = rows[i]
    a._check(r, _read("allocation_cases"), _read("ao_threshold")["folds"][i],
             _read("allocation_history"), i)
    for name, g in r["groups"].items():
        for k in ("all", "both"):
            b = g[k]
            assert b["pairs"] == b["positive"]*b["negative"]
            for tag in a.STEPS:
                v = b[tag]
                for split in ("support", "decisions", "shared"):
                    assert np.sum(v[split], axis=0).tolist() == [b["pairs"], *v["counts"]]
                assert g["all"][tag]["support"][3] == [g["both"]["pairs"], *g["both"][tag]["counts"]]
                for q in ("best", "worst"):
                    e = v[q]
                    assert e["remaining"] == net(v["counts"]) - sum(e["net"]) + e["joint"]
                if name == a.H:
                    parts = [r["groups"][key][k][tag]["counts"] for key in a.BITS]
                    assert np.sum(parts, axis=0).tolist() == v["counts"]
            assert net(b["full"]["counts"]) == net(b["change"]["counts"]) + net(b["ao"]["counts"])
        for t in a.STEPS:
            assert np.add(g["none"][t], g["short"][t]).tolist() == np.sum(
                g["all"][t]["support"][:2], axis=0).tolist()[1:]


@pytest.mark.parametrize("i", range(5))
def test_queue_hits_and_repeated_roles(rows, i):
    for q, cells in rows[i]["queue"].items():
        prior = _read("ao_threshold")["folds"][i]["queue"][q]
        for m, x in cells.items():
            assert m[0] == m[2]
            for t, (b, c) in a.STEPS.items():
                for j, b0 in ((0, b), (-1, c)):
                    assert x["fn"][t][j] == (m[a.HITS.index(b0)] == "0") * x["n"]
        for hit in ("0", "1"):
            old = [x for m, x in prior.items() if m[2] == hit]
            new = [x for m, x in cells.items() if m[1] == hit]
            assert sum(x["n"] for x in old) == sum(x["n"] for x in new)
            for k in ("no_sttc", "with_sttc", "as_negative"):
                assert np.array_equal(np.sum([x[k]["ao"] for x in new], axis=0),
                                      np.sum([x[k]["full"] for x in old], axis=0))
                assert all(net(x[k]["change"]) == net(x[k]["full"]) - net(x[k]["ao"]) for x in new)


def test_report(rows):
    text = (Path(__file__).parents[1] / "arena/next/ap_threshold.md").read_text(encoding="utf-8")
    for i, r in enumerate(rows):
        g = r["groups"]["01"]
        b = g["both"]
        for tag, label in (("full", "AL"), ("change", "AO")):
            x = b[tag]
            row = [str(i), label, str(b["positive"]), str(b["negative"]), str(b["pairs"]),
                   " / ".join(str(int(z)) for z in x["counts"])]
            row += [f"{n:+.0f}" for n in (net(x["counts"]), net(g["norm"]["both"][tag]),
                                          net(g["tiny"]["both"][tag]))]
            for k in ("best", "worst"):
                row.append(" / ".join(f"{n:+.0f}" for n in (*x[k]["net"], x[k]["remaining"])))
            assert "| " + " | ".join(row) + " |" in text
    assert net(rows[2]["groups"]["01"]["short"]["full"]) == 48
    assert sum(net(x["groups"]["01"]["both"]["change"]["counts"]) for x in rows) == -592
