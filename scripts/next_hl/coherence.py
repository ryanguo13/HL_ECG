"""Fit-only, registered evaluation of synchronous Fisher energy. No refit on dev."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, deploy, repolarization
from .c_cube import publish
from .decide import assess, average, decide
from .order_ledger import _read

REFS = ("T", "K")
PRIMARY = ("K", "Oshift", "Oenergy")
CUTS = ("Ocommon", "Odiff")


def _scores(data):
    # The original summary's by_class values are deltas vs T, not absolute AUCs.
    selected = {name: {"MI": average(rows, "classes", "MI", "auroc"),
                       "MI_only": average(rows, "groups", "MI_only", "rate")}
                for name, rows in data["folds"].items()}
    return {"selected": selected, "fixed": data["matched_grid"]["mean"]}


def _better(left, right):
    return left is not None and right is not None and left > right


def _contrast(scores, ref):
    a, b = scores["O"], scores[ref]
    return {"MI": _better(a["MI"], b["MI"]),
            "MI_only": _better(b["MI_only"], a["MI_only"])}


def gate(data):
    s, folds = data["summary"], data["folds"]
    arm, t = s["O"], s["T"]
    checks = decide("C", {"C": arm, "T": t})["checks"]
    checks.update(sttc_gain=arm["by_class"]["STTC"] > 0,
                  sttc_mi_vs_T=_better(t["groups"]["STTC_MI"]["rate"], arm["groups"]["STTC_MI"]["rate"]),
                  macro_K=arm["auroc"] > s["K"]["auroc"],
                  folds_K=sum(a["macro"]["auroc"] > b["macro"]["auroc"]
                              for a, b in zip(folds["O"], folds["K"], strict=True)) >= 3)
    for mode, scores in _scores(data).items():
        for ref in PRIMARY:
            for metric, yes in _contrast(scores, ref).items():
                checks[f"{mode}_{metric}_vs_{ref}"] = yes
    return dict(checks=checks, pass_fit=all(checks.values()))


def effects(data):
    """Secondary contrasts are descriptive. They cannot qualify a control."""
    result = {}
    for mode, scores in _scores(data).items():
        detail = {ref: _contrast(scores, ref) for ref in ("Oskip", *CUTS)}
        result[mode] = dict(contrasts=detail, adjacent=all(detail["Oskip"].values()),
                            both_needed=all(all(detail[k].values()) for k in CUTS))
    return result


def _references():
    rows = constraint.published()["folds"]
    return {k: rows[k] for k in REFS}


def score():
    from .coherence_cases import audit
    from .coherence_design import NAMES
    refs = _references()
    data = assess(REFS + NAMES)
    folds = data["folds"]
    if any(json.loads(json.dumps(folds[k])) != refs[k] for k in REFS):
        raise ValueError("Changed T/K reference")
    data["matched_grid"] = constraint.fixed_grid(("K", *NAMES))
    data["decisions"] = {"O": gate(data)}
    data["effects"] = effects(data)
    pairs = constraint_pairs._audit(folds, REFS, NAMES)
    cases = audit(folds)
    publish("grouped_coherence", data)
    publish("coherence_pairs", pairs)
    publish("coherence_cases", cases)
    for name, s in data["summary"].items():
        print(name, f"{s['auroc']:.9f}", f"{s['by_class']['MI']:+.9f}",
              f"{s['groups']['MI_only']['rate']:.9f}", [r["chosen"] for r in folds[name]])
    print(data["decisions"], data["effects"])


def locked():
    from .coherence_design import NAMES
    data = _read("grouped_coherence")
    folds = data["folds"]
    if (set(folds) != set(REFS + NAMES) or any(folds[k] != v for k, v in _references().items())
            or data["decisions"] != {"O": gate(data)} or data["effects"] != effects(data)):
        raise ValueError("Changed coherence results")
    repolarization._check_predictions(folds, NAMES)
    return {k: folds[k] for k in NAMES}


def run(stage):
    if stage == "fit":
        from .coherence_fit import fit
        _references()
        fit()
    elif stage == "score":
        score()
    elif stage == "replay":
        from .coherence_fit import replay
        publish("coherence_replay", replay(locked()))
    elif stage == "deploy":
        from .coherence_design import NAMES, source
        locked()
        publish("deploy_coherence", deploy._audit("coherence", sources={k: source(k) for k in NAMES}))
    else:
        raise ValueError("Unknown fit-only stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        run(stage)
