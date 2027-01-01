"""Project released AD half-pair histograms onto the AC to AD disagreements."""

from fractions import Fraction

from . import conditional_cases as codec
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS

GROUPS = ("MI", "MI_norm", "MI_only", codec.HYP_NEG, codec.OTHER_REST)
ORDER = ("ADmean", "ADcov", "ADshift", "ADnoD")


def project(hist):
    """Classify changed half-layers by which deletions also depart from AC."""
    result = {}
    for bits, n in hist.items():
        if (len(bits) != len(codec.MODELS) or set(bits) - {"0", "1"}
                or type(n) is not int or n < 0):
            raise ValueError("Invalid joint AD mask")
        wrong = dict(zip(codec.MODELS, bits, strict=True))
        if wrong["AC"] == wrong["AD"]:
            continue
        key = "".join(str(int(wrong[k] == wrong["AD"])) for k in ORDER)
        result.setdefault(key, [0, 0])[int(wrong["AD"])] += n
    return result


def panel(group):
    rows = []
    rates = []
    for i, part, fold in zip(FOLDS, group["patterns"], group["folds"], strict=True):
        hist = part["rank2"]
        if fold["outer"] != i or not fold["pairs"] or sum(hist.values()) != 2 * fold["pairs"]:
            raise ValueError("Changed AD fold support")
        cells = project(hist)
        wins, losses = [sum(v[j] for v in cells.values()) for j in range(2)]
        ref = fold["arms"]["AD"]["vs"]["AC"]
        if (wins / 2, losses / 2) != (ref["fixed"], ref["introduced"]):
            raise ValueError("Different AC to AD changes")
        rows.append(dict(outer=i, pairs=fold["pairs"], cells2=cells))
        rates.append(Fraction(wins - losses, 2*fold["pairs"]))
    mean = sum(rates) / 5
    dropped = [(sum(rates)-r)/4 for r in rates]
    return dict(folds=rows, gain=float(mean), leave_fold_out=list(map(float, dropped)))


def audit():
    joint = _read("conditional_cases")
    codec.check_public(joint, _read("grouped_conditional")["folds"])
    return dict(order=list(ORDER), groups={k: panel(joint["groups"][k]) for k in GROUPS})


def summarize(data):
    for key, panel_data in data["groups"].items():
        counts = [[0, 0] for _ in range(4)]
        for row in panel_data["folds"]:
            for label, values in row["cells2"].items():
                dest = counts[int(label[:2], 2)]
                for j in (0, 1):
                    dest[j] += values[j]/2
        print(key, counts, [x-y for x, y in counts],
              [round(x * 1e6, 2) for x in panel_data["leave_fold_out"]])


if __name__ == "__main__":
    result = audit()
    publish("conditional_overlap", result)
    summarize(result)
