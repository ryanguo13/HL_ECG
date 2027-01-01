"""Rebuild the AA/AAperm comparison without any private inputs."""

from fractions import Fraction
from itertools import product

import pytest

from scripts.next_hl import subspace_tie as audit


@pytest.mark.parametrize("loss", list(product((0, 1, 2), repeat=3)))
def test_every_three_arm_half_tie(loss):
    masks = {}
    for cut in (0, 1):
        bits = "".join(str(int(x > cut)) for x in loss)
        masks[bits] = masks.get(bits, 0) + 1
    p = dict(positive=1, negative=1, rank2=masks, ties=[int(x == 1) for x in loss])
    r, total, delta = audit.partition(p, audit.ARMS)
    b, a, m = loss
    assert total == [v/2 for v in loss]
    assert r["both_fixed"] == max(b-max(a, m), 0)/2
    assert r["both_added"] == max(min(a, m)-b, 0)/2
    assert r["aa_only"] == max(m-a, 0)/2
    assert r["perm_only"] == max(a-m, 0)/2
    assert delta == Fraction(m-a, 2)


def test_public_fold_denominators_and_deletions():
    r = audit.analyze(audit._read("subspace_cases"), audit._read("grouped_subspace"))
    assert r == audit._read("subspace_tie")
    for panel in r["groups"].values():
        for row in panel["folds"]:
            assert row["aa_only"] == row["perm_added"] + row["aa_fixed"]
            assert row["perm_only"] == row["aa_added"] + row["perm_fixed"]
    mi = r["groups"]["MI"]
    assert [x["net"] for x in mi["folds"]] == [-16, -192, -284, 452, 30]
    exact = [Fraction(int(x["net"]), x["pairs"]) for x in mi["folds"]]
    assert r["macro"]["mean"] == float(sum(exact) / 25)
    assert r["macro"]["omit"] == [float((sum(exact)-x)/20) for x in exact]
    assert all(x < 0 for x in r["groups"][audit.HYP_NEG]["auroc"]["omit"])
    assert all(x > 0 for x in r["groups"]["MI_norm"]["auroc"]["omit"])


def test_wrong_fold_denominator_and_half_loss_are_rejected():
    cases, data = audit._read("subspace_cases"), audit._read("grouped_subspace")
    p = cases["groups"]["MI"]["patterns"][0]
    p["ties"][audit.MODELS.index("AA")] += 1
    with pytest.raises(ValueError, match="ties"):
        audit.analyze(cases, data)
    p["ties"][audit.MODELS.index("AA")] -= 1
    data["folds"]["AA"][0]["classes"]["MI"]["pairs"] += 1
    with pytest.raises(ValueError, match="AUROC"):
        audit.analyze(cases, data)
