"""Project existing fit-only half-pair counts onto AE and its timing controls."""

from fractions import Fraction

from .c_cube import publish
from .order_ledger import _read
from .orientation_cases import check_public

ARMS = ("AE", "AEsort", "AEpool")
GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_CD", "HYP_no_STTC")


def project(models, row):
    """Code a flip against AC, sharing both endpoints and the same tie threshold."""
    indices = [models.index(k) for k in ("AC", *ARMS)]
    cells = {format(i, "03b"): [0, 0] for i in range(8)}
    total = 2*row["positive"]*row["negative"]
    if total <= 0 or sum(row["rank2"].values()) != total:
        raise ValueError("Empty or incomplete panel")
    for bits, count in row["rank2"].items():
        if len(bits) != len(models) or set(bits)-{"0", "1"} or type(count) is not int or count < 0:
            raise ValueError("Invalid half pair")
        ac = bits[indices[0]]
        flips = "".join(str(int(bits[j] != ac)) for j in indices[1:])
        cells[flips][int(ac == "0")] += count
    return cells


def compare(panel, rows, j):
    """A positive difference means fewer inversions with AE than with the control."""
    net, rates = [], []
    for f, cells in zip(panel["folds"], rows, strict=True):
        def wins(b):
            return sum(x-y for k, (x, y) in cells.items() if k[b] == "1")
        n = wins(0)-wins(j)
        ref = f["arms"][ARMS[j]]["vs"]["AE"]
        if n != 2*(ref["introduced"]-ref["fixed"]):
            raise ValueError("Joint counts do not reproduce the published change")
        net.append(n/2)
        rates.append(Fraction(n, 2*f["pairs"]))
    return dict(net=net, mean=float(sum(rates)/5), leave_fold_out=[float((sum(rates)-r)/4) for r in rates])


def audit(data, joint):
    check_public(joint, data["folds"])
    result = {}
    for name in GROUPS:
        p = joint["groups"][name]
        rows = [project(joint["models"], r) for r in p["patterns"]]
        cells = {k: [sum(r[k][i] for r in rows)/2 for i in (0, 1)] for k in rows[0]}
        result[name] = dict(cells=cells, by_fold_half_counts=rows,
                            vs={ARMS[j]: compare(p, rows, j) for j in (1, 2)})
    return dict(base="AC", flip_order=ARMS, groups=result)


if __name__ == "__main__":
    report = audit(_read("grouped_orientation"), _read("orientation_cases"))
    publish("orientation_overlap", report)
    for key, group in report["groups"].items():
        print(key, group["cells"]["111"], group["cells"]["100"],
              [(k, sum(v["net"]), sum(x > 0 for x in v["leave_fold_out"])) for k, v in group["vs"].items()])
