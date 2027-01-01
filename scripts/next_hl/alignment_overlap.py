"""Post-registration diagnostic. Join AF and AE errors on identical grouped-fit pairs."""

from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import alignment, observe, orientation
from .alignment_cases import CLASSES, _masks
from .c_cube import publish
from .constraint_pairs import _load
from .energy_overlap import _histogram
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS


ARMS = ("AC", "AE", "AF", "AFturn", "AFqrank", "AFrrank", "AFdot", "AFwedge")
GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_no_STTC", "HYP_CD")


def _project(hist, names, subset):
    slots = [names.index(k) for k in subset]
    out = Counter()
    for key, n in hist.items():
        if len(key) != len(names) or set(key) - {"0", "1"} or type(n) != int or n < 0:
            raise ValueError("Bad joint histogram")
        out["".join(key[j] for j in slots)] += n
    return out


def _counts(truth, raw):
    if raw.shape != (len(ARMS), len(truth)) or not np.isfinite(raw).all():
        raise ValueError("Invalid raw scores")
    hist = np.zeros(256, dtype=np.int64)
    for _, loss in _loss_blocks(truth, raw):
        hist += _histogram(loss > 0) + _histogram(loss > 1)
    return {format(j, "08b"): int(n) for j, n in enumerate(hist) if n}


def describe(rows):
    """Pairs are never compared across folds. Keep initial AC errors separate."""
    result = {}
    for k in ARMS[1:2] + ARMS[3:]:
        totals = {b: [0., 0.] for b in ("both", "AF_only", "control_only", "neither")}
        gains, net = [], []
        for hist in rows:
            n, change = sum(hist.values()), 0
            for (ac, af, control), mass in _project(hist, ARMS, ("AC", "AF", k)).items():
                label = ("neither", "control_only", "AF_only", "both")[2*(af != ac)+(control != ac)]
                totals[label][int(ac == "0")] += mass/2
                change += (int(control)-int(af))*mass
            net.append(change/2)
            gains.append(change/n)
        result[k] = dict(transitions=totals, net=net, mean=sum(gains)/len(rows))
    return result


def check_public(report):
    if (report["split"] != "fit" or report["arms"] != list(ARMS)
            or set(report["groups"]) != set(GROUPS)):
        raise ValueError("Unexpected AF diagnostic layout")
    for tag, subset in (("orientation", ["AC", "AE"]), ("alignment", ["AC", *ARMS[2:]])):
        data = _read(tag + "_cases")
        for key, group in report["groups"].items():
            old = data["groups"][key]["patterns"]
            rows = group["rank2"]
            for i, previous, hist in zip(FOLDS, old, rows, strict=True):
                if (_project(hist, ARMS, subset) != _project(previous["rank2"], data["models"], subset)
                        or sum(hist.values()) != 2*previous["positive"]*previous["negative"]):
                    raise ValueError(f"Changed {tag} half-pairs in {key} fold {i}")
            if group["vs"] != describe(rows):
                raise ValueError("Transition count drift")


def analyze():
    locks = {**orientation.locked(), **alignment.locked()}
    y, fold = observe.index()
    rows = {key: [] for key in GROUPS}
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        scores = _load(ARMS, i, labels.shape, locks)[0]
        masks = _masks(labels)
        for key in GROUPS:
            name, keep = masks[key]
            c = CLASSES.index(name)
            rows[key].append(_counts(labels[keep, c], scores[:, keep, c]))
    return dict(split="fit", arms=list(ARMS), groups={k: dict(rank2=r, vs=describe(r)) for k, r in rows.items()},
                definitions=dict(rank2="Two common half-loss layers, error bits in arm order.",
                                 transitions="Relative to AC. [AC wrong, AC correct] in each flip cell.",
                                 net="Net repairs by AF versus the named arm, one count per fold.",
                                 mean="Average of within-fold AUROC changes, AF minus named arm."))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = analyze()
        check_public(report)
        publish("alignment_overlap", report)
