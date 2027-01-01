"""AC deletion sensitivity. Synthetic pair enumeration and public fit totals only."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from scripts.next_hl import cross_sensitivity as cs
from scripts.next_hl.split import PUBLIC


def _brute(y, scores, mask):
    positives = scores[mask & y]
    negatives = scores[mask & ~y]
    diff = positives[:, None] - negatives[None, :]
    return Fraction(int(2*(diff < 0).sum() + (diff == 0).sum()), 2*diff.size)


def test_half_ties_nonmembers_and_both_sides_of_a_deleted_pair():
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0], bool)
    scores = np.array([[0., 3., 2., 0., 1., 2., 30., -1.],
                       [1., 2., 3., 2., 3., 3., -3., 10.]])
    mask = np.arange(len(y)) < 6
    counts = cs._counts(y, scores, mask)
    base, omitted = cs._contrast(counts, 0, 1)
    assert base == _brute(y, scores[1], mask) - _brute(y, scores[0], mask)
    for i, value in enumerate(omitted):
        keep = mask & (np.arange(len(y)) != i)
        assert value == _brute(y, scores[1], keep) - _brute(y, scores[0], keep)
        assert counts[3][i] == (6 if mask[i] else 9)
    assert omitted[-2:] == [base, base]
    with pytest.raises(ValueError):
        cs._counts(y, scores, mask & (np.arange(len(y)) >= 2))
    scores[0, -1] = np.nan
    with pytest.raises(ValueError):
        cs._counts(y, scores, mask)


def test_five_fold_weights_exact_zero_and_margin_are_distinct():
    # Unequal fold sizes and one fold with negative effect. Deleting that
    # fold and deleting one record from it have different denominators.
    rows = [(Fraction(-1, 4), [Fraction(-1, 2), Fraction(0)])]
    rows += [(Fraction(1, 8), [Fraction(1, 8)] * n) for n in (3, 4, 5, 6)]
    result = cs._sensitivity(rows, Fraction(1, 20))
    assert result["delta"] == 1/20
    assert result["omit"] == [1/8] + [1/32]*4
    assert result["record"] == dict(n=20, low=0., high=.1, ties=1, negative=0, below_margin=1)
    with pytest.raises(ValueError):
        cs._sensitivity(rows[:-1])


def test_macro_recomputes_all_classes_and_rejects_a_hidden_tie_change():
    values = [(Fraction(i, 20), [Fraction(i+1, 20), Fraction(1-i, 20)]) for i in range(5)]
    assert cs._macro(values) == (Fraction(1, 10), [Fraction(3, 20), Fraction(-1, 20)])
    raw = np.zeros((len(cs.MODELS), 3, 5))
    raw[cs.MODELS.index("ACdiag"), 1:, 1] = 1.
    cs._verify_order(raw, cs.MODELS)
    raw[cs.MODELS.index("ACdiag"), 1:, 0] = 1.
    with pytest.raises(ValueError, match="non-MI"):
        cs._verify_order(raw, cs.MODELS)


def test_public_folds_margins_and_non_gate_reversals():
    result, data, cases = map(cs._read, ("cross_sensitivity", "grouped_cross", "cross_cases"))
    cs.check_public(result, data, cases)
    vs = result["vs"]
    for ref in ("T", "P"):
        macro = vs[ref]["macro"]
        threshold = .001 if ref == "T" else .0001
        assert min(macro["omit"]) >= threshold and not macro["record"]["below_margin"]
        # One deletion changes one fold by exactly five times the change in the mean.
        assert min(macro["folds"]) + 5*(macro["record"]["low"]-macro["delta"]) > 0
    for ref in ("T", "P", "K", *cs.cross.CONTROLS):
        for group in ({"MI", "macro", "MI_only", "STTC_MI", *cs.CLASSES} & vs[ref].keys()):
            metric = vs[ref][group]
            assert min(metric["omit"]) > 0 and metric["record"]["low"] > 0
    assert min(vs["P"]["MI_norm"]["omit"]) > 0 and vs["P"]["MI_norm"]["record"]["low"] > 0
    assert vs["P"]["STTC_MI"]["omit"].index(min(vs["P"]["STTC_MI"]["omit"])) == 4
    flips = {(k, g, i) for k, panel in vs.items() for g, r in panel.items()
             for i, d in enumerate(r["omit"]) if d*r["delta"] < 0}
    assert flips == {("ACoff", "MI_norm", 1), ("ACraw", "MI_only", 4), ("ACcross", "MI_norm", 4)}
    for panel in vs.values():
        for r in panel.values():
            assert min(r["record"][k]*r["delta"] for k in ("low", "high")) > 0
    for ref in cs.cross.NAMES[1:]:
        for name in ("delta", "folds", "omit"):
            np.testing.assert_allclose(vs[ref]["macro"][name], np.asarray(vs[ref]["MI"][name])/5,
                                       rtol=0, atol=1e-18)


def test_public_minima_match_the_report():
    vs = cs._read("cross_sensitivity")["vs"]
    text = (PUBLIC / "cross_sensitivity.md").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith(("| AC", "| P "))]
    for name, line in zip(cs.REFS[:8], lines, strict=True):
        label, *fields = [x.strip() for x in line.split("|")[1:-1]]
        assert label == name
        for key, field in zip(("macro", "MI", "MI_only", "MI_norm"), fields, strict=True):
            values = vs[name][key]
            assert field.replace("−", "-") == (
                f"{min(values['omit'])*1e6:.2f} / {values['record']['low']*1e6:.2f}")


@pytest.mark.parametrize("change", ["fold", "domain", "margin", "sign"])
def test_public_rejects_changed_support_or_results(change):
    data, cases = map(cs._read, ("grouped_cross", "cross_cases"))
    result = deepcopy(cs._read("cross_sensitivity"))
    macro = result["vs"]["P"]["macro"]
    if change == "fold":
        macro["omit"][1] += 1e-6
    elif change == "domain":
        result["n"] -= 1
    elif change == "margin":
        macro["record"]["below_margin"] = 1
    else:
        macro["record"]["negative"] = 1
    with pytest.raises(ValueError):
        cs.check_public(result, data, cases)
