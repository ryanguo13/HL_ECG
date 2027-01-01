"""Same-pair V audit. Split only the negative side of the registered MI-only group."""

from collections import Counter
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from . import enrichment
from .c_cube import publish
from .constraint_pairs import _load
from .enrichment_cases import CLASSES, MODELS, _dense, _masks, _partition
from .enrichment_effects import ARMS
from .observe import index
from .order_ledger import _read
from .split import FOLDS

ORDER = (*ARMS, "Vraw", "Vcat")
GROUPS = ("MI_only", "MI_norm", "STTC_MI", "HYP_no_STTC")
CELLS = {"+".join(names): sum(1 << CLASSES.index(c) for c in names)
         for n in (1, 2, 3) for names in combinations(CLASSES[2:], n)}
WIDTH = 1 << len(ORDER)
BITS = ((np.arange(WIDTH) >> np.arange(len(ORDER)-1, -1, -1)[:, None]) & 1).astype(bool)
PROJECTION = sum(((np.arange(1 << len(MODELS)) >> (len(MODELS)-MODELS.index(k)-1)) & 1) << j
                 for j, k in enumerate(reversed(ORDER)))


def _project(part, field="rank2"):
    """Marginalize the original 11 error bits, preserving their joint outcomes."""
    p, n = part["positive"], part["negative"]
    size = {"rank2": 2*p*n, "fn": p, "fp": n}[field]
    out = np.zeros(WIDTH, np.int64)
    np.add.at(out, PROJECTION, _dense(part[field], size))
    return out


def _split(labels, raw, prob, expected):
    if (labels.dtype != bool or labels.ndim != 2 or labels.shape[1] != len(CLASSES)
            or not labels.any(1).all()):
        raise ValueError("Invalid fit labels")
    mi = CLASSES.index("MI")
    codes = labels @ (1 << np.arange(len(CLASSES)))
    positive = codes == 1 << mi
    parts = {}
    for key, code in CELLS.items():
        keep = positive | (codes == code)
        parts[key] = _partition(positive[keep], raw[:, keep, mi], prob[:, keep, mi])
    # Each cell repeats all the MI-only positives. Only the negatives partition.
    if (any(p["positive"] != expected["positive"] or p["fn"] != expected["fn"]
            for p in parts.values())
            or sum(p["negative"] for p in parts.values()) != expected["negative"]
            or np.sum([p["ties"] for p in parts.values()], axis=0).tolist() != expected["ties"]
            or any(sum((Counter(p[k]) for p in parts.values()), Counter()) != expected[k]
                   for k in ("rank2", "fp"))):
        raise ValueError("MI cells do not reproduce the 11-arm fold")
    return {k: dict(negative=p["negative"], rank2=_project(p).tolist()) for k, p in parts.items()}


def _joint(counts):
    """Four Vfull/V states, each with the four Vraw/Vcat outcomes in bit order."""
    base, r, d, v, _, _ = BITS
    states = dict(fixed=base & ~v, added=~base & v, shared=base & v, correct=~base & ~v)

    def table(mask):
        return np.where(mask, counts, 0).reshape(-1, 4).sum(0).tolist()

    by_v = {k: table(mask) for k, mask in states.items()}
    flips = {}
    for key in ("111", "101", "011", "001"):
        same = ((base ^ r) == (key[0] == "1")) & ((base ^ d) == (key[1] == "1"))
        flips[key] = {k: table(states[k] & same) for k in ("fixed", "added")}
    return dict(by_v=by_v, flips=flips)


def _summary(counts, denominator=None):
    """Pool counts, never rank across folds. Net positive means additional errors."""
    counts = np.asarray(counts)
    pairs = counts.sum(1) // 2
    if (counts.shape != (len(FOLDS), WIDTH) or counts.dtype.kind not in "iu"
            or (counts < 0).any() or (counts.sum(1) != 2 * pairs).any()):
        raise ValueError("Invalid half-pair counts")
    losses = counts @ BITS.T / 2
    net = losses[:, 1:] - losses[:, :1]
    result = _joint(counts.sum(0) / 2)
    result.update(pairs=int(pairs.sum()), fold_pairs=pairs.tolist(), fold_net=net.tolist(),
                  net=net.sum(0).tolist(),
                  mean_loss_change=(net / pairs[:, None]).mean(0).tolist() if pairs.all() else None)
    if denominator is not None:
        result["mean_contribution"] = (net / np.asarray(denominator)[:, None]).mean(0).tolist()
    return result


def _threshold(cases):
    group = cases["groups"]["HYP_no_STTC"]
    result = {}
    for key in ("fn", "fp"):
        hist = sum(_project(p, key) for p in group["patterns"])
        errors = (BITS @ hist).tolist()
        if errors != [group["total"]["arms"][k][key] for k in ORDER]:
            raise ValueError("Inconsistent HYP decisions")
        result[key] = dict(errors=errors, by_v=_joint(hist)["by_v"])
    tracked = cases["tracked"]["total"]
    for key, flag in (("new_fn", "tp"), ("recovered_fn", "fn")):
        row = tracked[key]
        result[key] = dict(n=row["n"], changed=[row[k][flag] for k in ORDER],
                           also_V=[row[k]["both_" + flag + "_with_V"] for k in ORDER])
    return result


def summarize(parts, cases):
    if cases["models"] != list(MODELS):
        raise ValueError("Different model order")
    refs = {g: cases["groups"][g]["patterns"] for g in GROUPS}
    cells = {key: [] for key in CELLS}
    for row, ref in zip(parts, refs["MI_only"], strict=True):
        if set(row) != set(CELLS) or sum(c["negative"] for c in row.values()) != ref["negative"]:
            raise ValueError("Different negative support")
        for key, cell in row.items():
            n, a = cell["negative"], np.asarray(cell["rank2"])
            if (type(n) is not int or n < 0 or a.shape != (WIDTH,) or a.dtype.kind not in "iu"
                    or (a < 0).any() or a.sum() != 2 * n * ref["positive"]):
                raise ValueError("Inconsistent MI cell")
            cells[key].append(a)
        if not np.array_equal(sum(v[-1] for v in cells.values()), _project(ref)):
            raise ValueError("MI cells do not reconstruct the registered rank patterns")

    groups = {g: _summary([_project(p) for p in seq]) for g, seq in refs.items()}
    effects = _read("enrichment_effects")["groups"]
    for g, data in groups.items():
        for key, flip in data["flips"].items():
            if [sum(flip[k]) for k in ("fixed", "added")] != effects[g]["changed"][key]:
                raise ValueError("Different V flip decomposition")
    den = groups["MI_only"]["fold_pairs"]
    groups.update({key: _summary(h, den) for key, h in cells.items()})
    # Two additional overlapping views. Add within folds before computing rates.
    for flag, name in ((True, "any_HYP"), (False, "no_HYP")):
        hist = np.sum([v for k, v in cells.items() if ("HYP" in k) == flag], axis=0)
        groups[name] = _summary(hist, den)
    return dict(groups=groups, hyp_threshold=_threshold(cases))


def check_public(report):
    if (report["split"] != "fit" or report["models"] != list(ORDER)
            or report["summary"] != summarize(report["partitions"], _read("enrichment_cases"))):
        raise ValueError("Changed V cell audit")


def analyze():
    rows = {**_read("grouped_enrichment")["folds"], **enrichment.locked()}
    cases = _read("enrichment_cases")
    y, fold = index()
    parts = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, prob = _load(MODELS, i, labels.shape, rows)
        parts.append(_split(labels, raw, prob, cases["groups"]["MI_only"]["patterns"][i]))
        masks = _masks(labels)
        for g in GROUPS[1:]:
            target, mask = masks[g]
            c = CLASSES.index(target)
            actual = _partition(labels[mask, c], raw[:, mask, c], prob[:, mask, c])
            if actual != cases["groups"][g]["patterns"][i]:
                raise ValueError("Different control group ranking or decisions")
    return dict(split="fit", models=list(ORDER), partitions=parts, summary=summarize(parts, cases),
                definitions=dict(
                    partitions="Folds 0..4. Each cell uses MI-only positives and the exact negative "
                               "label set. rank2 indexes error bits in models order, MSB first. "
                               "Two layers per pair at raw loss >0 and >0.5, equal raw scores cost 0.5.",
                    net="Additional errors vs Vfull in models[1:] order. Average within-fold rates "
                        "equally. Contributions use all MI_only pairs in the respective fold.",
                    by_v="Vfull to V. Each row counts both controls correct, only Vraw correct, "
                         "only Vcat correct, both wrong. Flips subset fixed/added by whether "
                         "VnoD, VnoR and V changed Vfull's ordering, in that order.",
                    hyp_threshold="No STTC. Strict p > 0.5. Counts in models order. Among J to K new "
                                  "or recovered misses, changed counts recoveries or renewed misses, "
                                  "also_V their intersection with V."))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = analyze()
        check_public(report)
        publish("v_cells", report)
    print("Net new inversions vs Vfull", ORDER[1:])
    for group, row in report["summary"]["groups"].items():
        print(group, row["net"])
