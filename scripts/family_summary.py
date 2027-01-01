"""Compare registered dev runs in the supplied order, with seed_v0 as reference."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np

from harness.metrics import SUPERCLASS_NAMES, evaluate_multilabel_predictions, tune_thresholds_f1
from scripts.compare_runs import compare
from scripts.record_run import ROOT, _check_labels

SEED = "seed_v0"
# Same official order as record_run.verify. Replaying dev needs no fit cache or ECGs.
DEV_N = 2146
DEV_SHA = "97bc65cce1ced8223066b89251d24e4cf6e7d62bb929f25db74c20777d396511"
FIT_SHA = "6aa29f80d67ce9307bc33500aceadeb7124d35482331476f6ece27f62ef0e764"
TARGETS = {
    "F1": ("MI", "CD"), "F2": ("CD", "NORM"), "F3": ("HYP",),
    "F4": ("CD", "STTC"), "F5": ("MI", "STTC"),
}
MODES = ("tuned", "fixed_05")


class Run(NamedTuple):
    report: dict
    y: np.ndarray
    p: np.ndarray
    thresholds: np.ndarray


def _load(root: Path, name: str) -> Run:
    report = json.loads((root / "arena" / name / "metrics.json").read_text(encoding="utf-8"))
    if (report["split"] != "dev" or report["n"] != DEV_N
            or report["classes"] != list(SUPERCLASS_NAMES)
            or report["label_order_sha256"] != {"fit": FIT_SHA, "dev": DEV_SHA}):
        raise ValueError(f"{name}: unexpected registered split, classes or label order")
    cache = root / "results" / "cache" / name
    with np.load(cache / "dev.npz", allow_pickle=False) as data:
        y, p = data["y"], data["p"]
    t = np.load(cache / "thresholds.npy", allow_pickle=False)
    if y.dtype.kind not in "buif" or _check_labels(y, DEV_N) != DEV_SHA:
        raise ValueError(f"{name}: unexpected dev label order")
    for key, array, shape in (("probabilities", p, y.shape), ("thresholds", t, (len(SUPERCLASS_NAMES),))):
        if (array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all()
                or (array < 0).any() or (array > 1).any()):
            raise ValueError(f"{name}: invalid {key}")
    if sha256(p.astype("<f8").tobytes()).hexdigest() != report["dev_probability_sha256"]:
        raise ValueError(f"{name}: probability digest mismatch")
    if not np.array_equal(t, tune_thresholds_f1(y, p)):
        raise ValueError(f"{name}: thresholds do not replay")
    if evaluate_multilabel_predictions(y, p, t) != report["metrics"]:
        raise ValueError(f"{name}: dev metrics do not replay")
    return Run(report, y, p, t)


def _pairs(runs):
    results = {}
    for (a, x), (b, y) in combinations(runs.items(), 2):
        if not np.array_equal(x.y, y.y):
            raise ValueError(f"{a} and {b}: unequal dev labels")
        pair = compare(x.y, x.p, y.p, x.thresholds, y.thresholds)
        pair.update(baseline=a, challenger=b, n=len(x.y),
                    baseline_sha256=x.report["dev_probability_sha256"],
                    challenger_sha256=y.report["dev_probability_sha256"])
        results[a, b] = pair
    return results


def _counts(rows, labels=SUPERCLASS_NAMES):
    wins, losses, wrong = (sum(len(rows[c][k]) for c in labels)
                           for k in ("wins", "losses", "both_wrong"))
    return f"{wins} / {losses} / {wrong}（{wins - losses:+d}）"


def _overlap(pairs, a, b, mode):
    if a == SEED:
        return "—"

    def repairs(name):
        return {(c, i) for c, row in pairs[SEED, name][mode].items() for i in row["wins"]}

    left, right = repairs(a), repairs(b)
    return f"{len(left - right)} / {len(left & right)} / {len(right - left)}"


def _cd_errors(run, threshold):
    y = run.y.astype(bool)
    pred = run.p > threshold
    cd = y[:, SUPERCLASS_NAMES.index("CD")]
    values = []
    for positive in (False, True):
        for label in ("MI", "STTC"):
            col = SUPERCLASS_NAMES.index(label)
            group = cd & (y[:, col] == positive)
            errors = group & (pred[:, col] != positive)
            values.append(f"{errors.sum()}/{group.sum()}")
    return " | ".join(values)


def _render(runs, pairs):
    seed = runs[SEED]
    ref = seed.report["metrics"]["threshold_free"]
    ordered = sorted(runs, key=lambda n: -runs[n].report["metrics"]["threshold_free"]["macro_auroc"])
    lines = [
        "# Track A 候选策略比较 · Fold 9", "",
        f"开发集共 {len(seed.y):,} 条记录。主指标为 dev Macro-AUROC，按降序列出。"
        "fit 留一分数用于内部验证，可能受超参选择或固定词典影响。", "",
        "| 策略 | fit 留一 AUROC | dev AUROC | Δ 对种子 | AUPRC | F1 调阈值 | F1 固定 0.5 | 部署 B | CPU P95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ordered:
        r = runs[name].report
        m = r["metrics"]
        free = m["threshold_free"]
        score = free["macro_auroc"]
        lines.append(
            f"| [{name}]({name}/metrics.json) | {r['fit_loo']['macro_auroc']:.6f} | {score:.6f} "
            f"| {score - ref['macro_auroc']:+.6f} | {free['macro_auprc']:.6f} "
            f"| {m['at_val_tuned']['f1_macro']:.5f} | {m['at_0_5']['f1_macro']:.5f} "
            f"| {r['deployment_bytes']:,} | {r['cpu_p95_ms']:.3f} |"
        )
    lines += [
        "", "上表分数均为宏平均。下表前五列为各类 AUROC 变化，后三列为 AUPRC 变化，均用候选值减去 seed_v0 对应值。", "",
        "| 策略 | NORM | MI | STTC | CD | HYP | MI ΔAP | STTC ΔAP | HYP ΔAP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ordered:
        if name == SEED:
            continue
        free = runs[name].report["metrics"]["threshold_free"]
        changes = [free[k][c] - ref[k][c] for k, labels in (
            ("per_class_auroc", SUPERCLASS_NAMES), ("per_class_auprc", ("MI", "STTC", "HYP"))
        ) for c in labels]
        lines.append(f"| {name} | " + " | ".join(f"{d:+.6f}" for d in changes) + " |")
    lines += [
        "", "## 逐对改判与种子错例的互补性", "",
        f"共 {seed.y.size:,} 个记录与标签的组合，同一记录可计多次。按概率严格大于阈值判正。"
        "调阈值使用各策略在 dev 上逐类取得的 F1 阈值，固定阈值统一为 0.5。", "",
        "从 A 换到 B，改判列为改对 / 改错 / 始终错（净改对）。"
        "修复列统计仅 A 修复 / 共同修复 / 仅 B 修复，范围为种子判错的组合"
        f"（调阈值 {np.count_nonzero((seed.p > seed.thresholds) != seed.y):,} 个，"
        f"固定 0.5 时 {np.count_nonzero((seed.p > .5) != seed.y):,} 个）。"
        "链接中的行号从 0 起。", "",
        "| A → B | 调阈值改判 | 固定改判 | 调阈值修复 | 固定修复 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for (a, b), pair in pairs.items():
        cells = [_counts(pair[m]) for m in MODES] + [_overlap(pairs, a, b, m) for m in MODES]
        lines.append(f"| [{a} → {b}](comparisons/{a}_to_{b}.json) | " + " | ".join(cells) + " |")
    targets = [(n, labels) for n in runs if (labels := TARGETS.get(n.partition("_")[0]))]
    if targets:
        lines += [
            "", "按[预注册](ideas.md)目标类合并计数，沿用改判列顺序。", "",
            "| 从种子换到 | 类别 | 判断数 | 调阈值改判 | 固定改判 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for name, labels in targets:
            cells = [_counts(pairs[SEED, name][m], labels) for m in MODES]
            lines.append(f"| {name} | {' + '.join(labels)} | {len(labels) * len(seed.y):,} | "
                         + " | ".join(cells) + " |")
    lines += [
        "", "## CD 标签阳性组", "",
        f"共 {int(seed.y[:, SUPERCLASS_NAMES.index('CD')].sum()):,} 条。"
        "误报分母为组内目标标签阴性条数，漏报分母为组内目标标签阳性条数。", "",
        "| 策略 | 阈值 | MI 误报 | STTC 误报 | MI 漏报 | STTC 漏报 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, run in runs.items():
        lines.append(f"| {name} | 调阈值 | {_cd_errors(run, run.thresholds)} |")
        lines.append(f"| {name} | 0.5 | {_cd_errors(run, 0.5)} |")
    lines += [
        "", "## 来源与局限", "",
        "fit 分数、体积及延迟取自各策略登记的 `metrics.json`。"
        "用本地 `results/cache/<策略>/dev.npz` 和 `thresholds.npy` 核对 dev 标签顺序、概率摘要，重算阈值和指标。"
        "组别仅由数据集标签事后划分。阈值改判不能单独证明排序改善，修复交集也不能预测联合策略收益。"
        "本表用于开发集比较，不能据此推断因果、临床结论或独立测试表现。", "",
        f"复现命令为 `python -B -m scripts.family_summary {' '.join(runs)}`。", "",
    ]
    return "\n".join(lines)


def summarize(root: Path, names: list[str]) -> Path:
    if (len(names) < 2 or SEED not in names or len(set(n.casefold() for n in names)) != len(names)
            or any(not re.fullmatch("[A-Za-z0-9_-]+", n) for n in names)):
        raise ValueError("Include seed_v0 and distinct, simple candidate names")
    runs = {n: _load(root, n) for n in [SEED] + [n for n in names if n != SEED]}
    pairs = _pairs(runs)
    summary = _render(runs, pairs)
    arena = root / "arena"
    pending = {}
    for (a, b), pair in pairs.items():
        path = arena / "comparisons" / f"{a}_to_{b}.json"
        content = json.dumps(pair, separators=(",", ":")) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Conflicting comparison: {path.name}")
        elif path in pending:
            raise ValueError(f"Ambiguous comparison name: {path.name}")
        else:
            pending[path] = content
    # Preflight the entire batch before creating any ledger. Never replace a pair.
    (arena / "comparisons").mkdir(exist_ok=True)
    for path, content in pending.items():
        with path.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(content)
    path = arena / "family_summary.md"
    if not path.exists() or path.read_text(encoding="utf-8") != summary:
        path.write_text(summary, encoding="utf-8", newline="\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    print(summarize(ROOT, parser.parse_args().names))


if __name__ == "__main__":
    main()
