"""Join published fold and deployment evidence, without any individual data."""

import csv
from io import StringIO
import json

from .decide import PRIMARY, candidates, decide, summarize, trigger
from .split import FOLDS, PUBLIC


def build():
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["phase", "arm", "role", "fit_group_macro_auroc", "delta_vs_T", "folds_up",
                     "fit_group_macro_auprc", "fp", "fn", "wins", "losses", "both_wrong",
                     "max_bytes", "mean_fold_cpu_p95_ms", "gate"])
    reference = None
    for phase in ("first", "second"):
        evidence = json.loads((PUBLIC / f"grouped_{phase}.json").read_bytes())
        deployments = json.loads((PUBLIC / f"deploy_{phase}.json").read_bytes())
        base = evidence["folds"]["T"]
        if reference is not None and base != reference:
            raise ValueError("Baseline changed between phases")
        reference = base
        if (set(evidence["folds"]) != set(candidates(phase))
                or set(deployments["arms"]) != set(evidence["folds"]) - ({"T"} if phase == "second" else set())
                or not deployments["reverse_order_bitwise_equal"] or deployments["cpu_threads"] != 1):
            raise ValueError("Incomplete evaluation")
        if evidence["residual_folds"] != {k: trigger(base, k) for k in ("C", "D")}:
            raise ValueError("Residual triggers differ")
        for name, rows in evidence["folds"].items():
            if name == "T" and phase == "second":
                continue
            if [r["fold"] for r in rows] != list(FOLDS) or sum(r["n"] for r in rows) != 17072:
                raise ValueError("Incomplete validation folds")
            s = summarize(rows)
            if s != evidence["summary"][name]:
                raise ValueError("Invalid summary")
            stats = deployments["arms"][name]
            if (stats["max_deployment_bytes"] >= 64 * 1024**2 or len(stats["folds"]) != 5
                    or stats["max_absolute_error"] > 2e-10):
                raise ValueError("Deployment check failed")
            gate = ""
            role = "baseline" if name == "T" else "control"
            if name in PRIMARY:
                decision = decide(name, evidence["summary"])
                if decision != evidence["decisions"][name]:
                    raise ValueError("Published gate mismatch")
                role, gate = "candidate", "advance" if decision["pass_fit"] else "stop"
            d = s["decisions"]
            writer.writerow([phase, name, role, f"{s['auroc']:.10f}", f"{s['delta']:+.10f}",
                             s["positive_folds"], f"{s['auprc']:.10f}", d["fp"], d["fn"], d["wins"],
                             d["losses"], d["both_wrong"], stats["max_deployment_bytes"],
                             f"{stats['mean_cpu_p95_ms']:.6f}", gate])
    return buf.getvalue()


if __name__ == "__main__":
    text = build()
    (PUBLIC / "lineage.csv").write_text(text, encoding="utf-8", newline="\n")
    print(text)
