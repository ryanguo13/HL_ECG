"""Render verified tournament statistics. The research interpretation is separate."""

from __future__ import annotations

import argparse

from scripts.family_summary import MODES, SUPERCLASS_NAMES, _counts
from scripts.record_run import ROOT
from scripts.tournament import ROUNDS, advance, auroc, checked_run, ensure_pairs, winner


def render(number, parent, runs, pairs, best, selected):
    base = runs[parent].report
    lines = [
        f"# 第 {number} 轮四选一 · Fold 9",
        "",
        f"父本为 {parent}。四支中 {best} 的开发集 Macro-AUROC 最高。"
        f"删减并复核父本后，保留 **{selected}**。排名使用未舍入值。",
        "",
        "## 训练、开发和部署",
        "",
        "| 策略 | fit 留一 AUROC | dev AUROC | 相对父本 | AUPRC | F1 @0.5 | 调阈值 F1 | 源码 B | 参数 B | 阈值 B | 总计 B | CPU P95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, run in runs.items():
        r = run.report
        m = r["metrics"]
        marker = "†" if "fit_loo_scope" in r else ""
        lines.append(
            f"| [{name}](../{name}/metrics.json){marker} | {r['fit_loo']['macro_auroc']:.8f} "
            f"| {auroc(r):.8f} | {auroc(r)-auroc(base):+.8f} | {m['threshold_free']['macro_auprc']:.6f} "
            f"| {m['at_0_5']['f1_macro']:.6f} | {m['at_val_tuned']['f1_macro']:.6f} "
            f"| {r['inference_bytes']:,} | {r['weights_bytes']:,} | {r['thresholds_bytes']:,} "
            f"| {r['deployment_bytes']:,} | {r['cpu_p95_ms']:.3f} |"
        )
    lines += [
        "",
        "表中均为宏平均。† 表示留一时固定了整个 fit 上学习的无监督词典。"
        "惩罚和概率标定只用 fit。留一分数参与了选参。字节数按实际部署文件计算，延迟受后台负载影响。",
        "",
        "## 各类相对父本的变化",
        "",
        "每格依次为 AUROC 和 AUPRC 的变化，正数代表提高。",
        "",
        "| 策略 | " + " | ".join(SUPERCLASS_NAMES) + " |",
        "| --- |" + " ---: |" * len(SUPERCLASS_NAMES),
    ]
    for name, run in runs.items():
        if name == parent:
            continue
        fields = []
        for label in SUPERCLASS_NAMES:
            def change(key):
                return (run.report["metrics"]["threshold_free"][key][label]
                        - base["metrics"]["threshold_free"][key][label])
            fields.append(f"{change('per_class_auroc'):+.6f} / {change('per_class_auprc'):+.6f}")
        lines.append(f"| {name} | " + " | ".join(fields) + " |")
    lines += [
        "",
        "## 逐对回退核查",
        "",
        "按同一行、同一标签比较，依次为改对 / 改错 / 始终错（净改对）。"
        "每个链接列出两套阈值下每类的 dev 零起行号。调阈值列使用各自的 F1 阈值，严格大于才判正。",
        "",
        "| 方向 | 调阈值 | 固定 0.5 |",
        "| --- | ---: | ---: |",
    ]
    for (a, b), pair in pairs.items():
        counts = " | ".join(_counts(pair[mode]) for mode in MODES)
        lines.append(f"| [{a} → {b}](../comparisons/{a}_to_{b}.json) | {counts} |")
    lines += ["", "开发集共 2,146 条记录。结构选型使用了该划分，结果不能作为独立终测成绩。", ""]
    return "\n".join(lines)


def summary(number, root=ROOT):
    parent, branches = ROUNDS[number]
    runs = {name: checked_run(root, name) for name in (parent, *branches)}
    best = winner({n: runs[n].report for n in branches})
    runs[best + "_pruned"] = checked_run(root, best + "_pruned")
    selected = advance(parent, best, {n: r.report for n, r in runs.items()})
    pairs = ensure_pairs(root, runs)
    body = render(number, parent, runs, pairs, best, selected)
    path = root / "arena" / f"round{number}" / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != body:
            raise ValueError("Existing summary differs from the registered results")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(body)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=ROUNDS)
    print(summary(parser.parse_args().round))
