"""Audit ranking disagreements and dev decisions in six existing waveform runs.

python -B -m scripts.t_overlap_audit reads only registered fit/dev artifacts.
It neither fits models nor searches for thresholds.
"""

from hashlib import sha256
import json

import numpy as np

from harness import metrics
from scripts.family_summary import DEV_SHA, FIT_SHA, ROOT


NAMES = ("T", "Y", "R", "X", "T_pruned", "F3")
CLASSES = metrics.SUPERCLASS_NAMES


def _fraction(num, den):
    return num / den if den else None


def _validate(y, values):
    if (y.ndim != 1 or not np.isin(y, (0, 1)).all()
            or values.shape != (len(NAMES), len(y))):
        raise ValueError("Expected aligned labels and one score vector per branch")


def ranking(y, scores, block=32):
    """Compress all positive/negative comparisons into 3**6 joint outcome bins.

    A digit is twice the loss: 0 for correct order, 1 for an exact tie, 2
    for a strict inversion. Only block * n_negative comparisons are live at
    once per operation. There is no sampling or score rounding.
    """
    _validate(y, scores)
    if block < 1 or scores.dtype.kind != "f" or not np.isfinite(scores).all():
        raise ValueError("Expected finite floating scores and a positive block size")
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    npos, nneg = pos.shape[1], neg.shape[1]
    if not npos or not nneg:
        raise ValueError("Ranking needs both positive and negative records")
    counts = np.zeros(3 ** len(NAMES), dtype=np.int64)
    for start in range(0, npos, block):
        code = np.zeros((min(block, npos - start), nneg), dtype=np.uint16)
        for p, n in zip(pos, neg, strict=True):
            v = p[start:start + block, None]
            code *= 3
            code += v < n
            code += v <= n
        counts += np.bincount(code.ravel(), minlength=len(counts))
    digits = np.indices((3,) * len(NAMES), dtype=np.int8).reshape(len(NAMES), -1)

    def count(mask):
        return int(counts[mask].sum())

    def mass(units):
        return int(counts @ units) / 2

    t = digits[0]
    total = npos * nneg
    shared = digits.min(axis=0)
    wrong = count(t == 2)
    common = count(shared == 2)
    result = {
        "n_pos": npos, "n_neg": nneg, "pairs": total,
        "t_inversions": wrong, "t_ties": count(t == 1), "t_loss": mass(t),
        "t_auroc": 1 - mass(t) / total,
        "all_inverted": common, "share_of_t_inversions": _fraction(common, wrong),
        "shared_loss": mass(shared), "share_of_t_loss": _fraction(mass(shared), mass(t)),
        "branches": {},
    }
    for i, name in enumerate(NAMES[1:], 1):
        other = np.delete(digits, i, axis=0)
        b = digits[i]
        result["branches"][name] = {
            "inversions": count(b == 2), "ties": count(b == 1),
            "auroc": 1 - mass(b) / total, "t_minus_branch_auroc": mass(b - t) / total,
            "repairs": count((t == 2) & (b == 0)), "cost": count((t == 0) & (b == 2)),
            "unique_repairs": count((other.min(axis=0) == 2) & (b == 0)),
            "unique_cost": count((other.max(axis=0) == 0) & (b == 2)),
            "repair_mass": mass(np.maximum(t - b, 0)), "cost_mass": mass(np.maximum(b - t, 0)),
            "unique_repair_mass": mass(np.maximum(other.min(axis=0) - b, 0)),
            "unique_cost_mass": mass(np.maximum(b - other.max(axis=0), 0)),
        }
    return result


def decisions(y, predictions):
    """Count errors by true class, using one slot per record and diagnosis."""
    _validate(y, predictions)
    if predictions.dtype.kind != "b":
        raise ValueError("Expected boolean decisions")
    result = {}
    for key, label in (("fp", 0), ("fn", 1)):
        err = predictions[:, y == label] != label
        n = int(err[0].sum())
        shared = int(err.all(axis=0).sum())
        result[key] = {
            "eligible": err.shape[1], "t": n, "all": shared, "share_of_t": _fraction(shared, n),
            "branches": {
                name: {"repairs": int((err[0] & ~b).sum()), "cost": int((~err[0] & b).sum())}
                for name, b in zip(NAMES[1:], err[1:], strict=True)
            },
        }
    return result


def _load(root, name):
    report = json.loads((root / "arena" / name / "metrics.json").read_text(encoding="utf-8"))
    cache = root / "results/cache" / name
    with np.load(cache / "fit_diagnostics.npz", allow_pickle=False) as data:
        fy, raw = data["fit_y"], data["loo_scores"]
    with np.load(cache / "dev.npz", allow_pickle=False) as data:
        dy, probs = data["y"], data["p"]
    thr = np.load(cache / "thresholds.npy", allow_pickle=False)
    for y, values, n, digest in ((fy, raw, 17072, FIT_SHA), (dy, probs, 2146, DEV_SHA)):
        if (y.shape != (n, len(CLASSES)) or values.shape != y.shape
                or not np.isin(y, (0, 1)).all() or not np.isfinite(values).all()
                or values.dtype != np.float64 or sha256(y.astype("u1").tobytes()).hexdigest() != digest):
            raise ValueError(f"{name}: invalid score matrix or record order")
    if (report["classes"] != list(CLASSES) or report["split"] != "dev"
            or sha256(probs.astype("<f8").tobytes()).hexdigest() != report["dev_probability_sha256"]
            or thr.shape != (len(CLASSES),) or thr.dtype != np.float64
            or metrics.evaluate_multilabel_predictions(dy, probs, thr) != report["metrics"]
            or metrics.compute_threshold_free_metrics(fy, raw) != report["fit_loo"]):
        raise ValueError(f"{name}: scores or saved thresholds disagree with registration")
    return fy, dy, raw, probs, thr


def analyze(root=ROOT):
    runs = [_load(root, name) for name in NAMES]
    fy, dy = runs[0][:2]
    if any(not np.array_equal(fy, a) or not np.array_equal(dy, b) for a, b, *_ in runs):
        raise ValueError("Mismatched labels")
    raw, probs, thr = (np.stack([r[i] for r in runs]) for i in (2, 3, 4))
    report = {
        "models": list(NAMES), "classes": list(CLASSES),
        "fit_fixed_dictionary": ["T", "Y", "R", "T_pruned"],
        "label_order_sha256": {"fit": FIT_SHA, "dev": DEV_SHA},
        "artifacts": {
            name: {"fit_loo_scores_sha256": sha256(raw[i].astype("<f8").tobytes()).hexdigest(),
                   "dev_probability_sha256": sha256(probs[i].astype("<f8").tobytes()).hexdigest(),
                   "dev_thresholds": thr[i].tolist()}
            for i, name in enumerate(NAMES)
        },
    }
    for split, y, values in (("fit_loo", fy, raw), ("dev", dy, probs)):
        rows = {c: ranking(y[:, j], values[:, :, j]) for j, c in enumerate(CLASSES)}
        report[split] = {
            "n": len(y), "by_class": rows,
            "t_macro_auroc": float(np.mean([r["t_auroc"] for r in rows.values()])),
            "t_minus_branch_macro_auroc": {
                name: float(np.mean([r["branches"][name]["t_minus_branch_auroc"] for r in rows.values()]))
                for name in NAMES[1:]
            },
        }
    for mode, boundary in (("fixed_05", .5), ("tuned", thr[:, None, :])):
        pred = probs > boundary
        report["dev"][mode] = {
            **{c: decisions(dy[:, j], pred[:, :, j]) for j, c in enumerate(CLASSES)},
            "all_labels": decisions(dy.ravel(), pred.reshape(len(NAMES), -1)),
        }
    return report


if __name__ == "__main__":
    output = ROOT / "arena/next/overlap.json"
    data = json.dumps(analyze(), indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.read_bytes() != data.encode("utf-8"):
            raise ValueError("Existing overlap audit differs")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
    print(output)
