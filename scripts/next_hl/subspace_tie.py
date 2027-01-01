"""AA minus AAperm from public half-pair histograms. No fitting or row access."""

from fractions import Fraction
from math import isclose

from .c_cube import publish
from .order_ledger import _read
from .subspace_cases import CLASSES, HYP_NEG, MODELS

ARMS = ("AAmi0", "AA", "AAperm")
GROUPS = ("MI", "MI_only", HYP_NEG, "MI_norm")
KEYS = ("all_correct", "perm_added", "aa_added", "both_added",
        "both_fixed", "aa_fixed", "perm_fixed", "all_wrong")


def partition(pattern, order):
    pos = [order.index(k) for k in ARMS]
    pairs = pattern["positive"] * pattern["negative"]
    counts = [0] * 8
    for bits, count in pattern["rank2"].items():
        if (len(bits) != len(order) or set(bits) - {"0", "1"}
                or type(count) is not int or count <= 0):
            raise ValueError("Invalid half-pair mask")
        counts[int("".join(bits[j] for j in pos), 2)] += count
    if not pairs or sum(counts) != 2 * pairs:
        raise ValueError("Missing half-pairs")
    loss = [sum(v for i, v in enumerate(counts) if i & bit) for bit in (4, 2, 1)]
    for i, value in zip(pos, loss, strict=True):
        ties = pattern["ties"][i]
        if (type(ties) is not int or not 0 <= ties <= min(value, 2*pairs-value)
                or (value - ties) % 2):
            raise ValueError("Inconsistent ties")
    aa, perm = counts[1]+counts[5], counts[2]+counts[6]
    row = dict(zip(KEYS, [v/2 for v in counts], strict=True))
    row.update(pairs=pairs, aa_only=aa/2, perm_only=perm/2, net=(aa-perm)/2)
    return row, [v/2 for v in loss], Fraction(aa-perm, 2*pairs)


def _rates(values):
    total = sum(values)
    return dict(folds=[float(x) for x in values], mean=float(total/5),
                omit=[float((total-x)/4) for x in values])


def analyze(cases, data):
    order = cases["models"]
    if order != list(MODELS):
        raise ValueError("Different arm order")
    groups, macro = {}, [Fraction()] * 5
    for g in (*CLASSES, *GROUPS[1:]):
        panel = cases["groups"][g]
        rows, rates = [], []
        for i, p, locked in zip(range(5), panel["patterns"], panel["folds"], strict=True):
            row, losses, delta = partition(p, order)
            if (locked["outer"] != i or any(p[k] != locked[k] for k in ("positive", "negative"))
                    or locked["pairs"] != row["pairs"]):
                raise ValueError("Changed fold support")
            for name, loss in zip(ARMS, losses, strict=True):
                if loss != locked["arms"][name]["loss"]:
                    raise ValueError("Different rank losses")
                if g in CLASSES:
                    old = data["folds"][name][i]["classes"][g]
                    if old["pairs"] != row["pairs"] or old["auroc"] != 1-loss/row["pairs"]:
                        raise ValueError("Class AUROC differs")
            if g in CLASSES:
                macro[i] += delta / len(CLASSES)
                if g != "MI" and row["aa_only"] + row["perm_only"]:
                    raise ValueError("Unexpected disagreement outside MI")
            rows.append(row)
            rates.append(delta)
        if g in GROUPS:
            groups[g] = dict(folds=rows, total={k: sum(r[k] for r in rows) for k in rows[0]},
                             auroc=_rates(rates))
    for i, x in enumerate(macro):
        a, b = (data["folds"][k][i]["macro"]["auroc"] for k in ARMS[1:])
        if not isclose(a-b, float(x), rel_tol=0, abs_tol=1e-15):
            raise ValueError("Macro fold mismatch")
    a, b = (data["summary"][k]["auroc"] for k in ARMS[1:])
    if not isclose(a-b, float(sum(macro)/5), rel_tol=0, abs_tol=1e-15):
        raise ValueError("Macro mean mismatch")
    return dict(split="fit", groups=groups, macro=_rates(macro),
                definition="AA minus AAperm. Fold order 0..4. Fixed and added are exclusive to "
                           "the named arm or common to both vs AAmi0. Each rank has two half-layers. "
                           "Omit drops one evaluation fold and averages the remaining four, no refit.")


if __name__ == "__main__":
    result = analyze(_read("subspace_cases"), _read("grouped_subspace"))
    publish("subspace_tie", result)
    print(result["macro"])
