"""A two-by-two audit from public V error patterns. No inference or model selection."""

from fractions import Fraction

from .c_cube import publish
from .enrichment import _read

ARMS = ("Vfull", "VnoD", "VnoR", "V")
GROUPS = ("MI", "MI_only", "MI_norm", "STTC_MI", "HYP_no_STTC")


def changes(patterns, order):
    """Each half-pair's bits say whether R alone, D alone and both changed the base."""
    indices = [order.index(k) for k in ARMS]
    out = {format(i, "03b"): [0, 0] for i in range(8)}
    pairs = patterns["positive"] * patterns["negative"]
    for bits, count in patterns["rank2"].items():
        if (len(bits) != len(order) or set(bits) - {"0", "1"}
                or type(count) is not int or count < 0):
            raise ValueError("Invalid rank pattern")
        base, *others = [int(bits[i]) for i in indices]
        key = "".join(str(v ^ base) for v in others)
        out[key][1-base] += count
    if not pairs or sum(sum(x) for x in out.values()) != 2 * pairs:
        raise ValueError("Missing pairs")
    # Signed repaired mass. Distinguish turning together from cancellation.
    net = [sum(w - l for k, (w, l) in out.items() if k[i] == "1") for i in range(3)]
    r, d, both = (Fraction(x, 2 * pairs) for x in net)
    return out, dict(R_only=r, D_only=d, joint=both, interaction=both-r-d,
                     R_average=(r+both-d)/2, D_average=(d+both-r)/2)


def analyze(cases):
    order = cases["models"]
    result = {}
    for group in GROUPS:
        g = cases["groups"][group]
        pooled, scores = {}, []
        for record, item in zip(g["folds"], g["patterns"], strict=True):
            counts, effects = changes(item, order)
            for key, (won, lost) in counts.items():
                v = pooled.setdefault(key, [0., 0.])
                v[0] += won / 2
                v[1] += lost / 2
            for field, name in zip(("R_only", "D_only", "joint"), ARMS[1:], strict=True):
                loss = record["arms"]
                if effects[field] * record["pairs"] != loss["Vfull"]["loss"] - loss[name]["loss"]:
                    raise ValueError("Fold loss mismatch")
            if effects["R_average"] + effects["D_average"] != effects["joint"]:
                raise ValueError("Incomplete allocation")
            scores.append(effects)
        if len(scores) != 5:
            raise ValueError("Missing outer fold")
        mean = {k: sum(r[k] for r in scores) / len(scores) for k in scores[0]}
        result[group] = dict(changed=pooled, folds=[{k: float(x) for k, x in s.items()} for s in scores],
                             mean={k: float(x) for k, x in mean.items()})
    return dict(split="fit", arms=list(ARMS), groups=result,
                definition="Bits are changes vs Vfull for R alone, D alone, both. Values are repairs "
                           "and new losses in half-pair units divided by two, including unchanged losses "
                           "and correct pairs under 000. Mean is within-fold AUROC change, folds equal.")


if __name__ == "__main__":
    report = analyze(_read("enrichment_cases"))
    publish("enrichment_effects", report)
    for key, row in report["groups"].items():
        print(key, [round(x*1e6, 1) for x in row["mean"].values()],
              [row["changed"][k] for k in ("111", "001", "101", "011")])
