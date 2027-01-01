"""Verify the registered Track A frontier and replay its three deployment tiers."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from scripts import record_run
from scripts.build_candidate import FAMILIES
from scripts.family_summary import DEV_N, DEV_SHA, FIT_SHA, SEED


FILES = {"inference_bytes": "inference.py", "weights_bytes": "weights.npz",
         "thresholds_bytes": "thresholds.npy"}


def _scores(report):
    metrics = report["metrics"]
    free = metrics["threshold_free"]
    return {
        "fit_loo_auroc": report["fit_loo"]["macro_auroc"],
        "dev_auroc": free["macro_auroc"], "dev_auprc": free["macro_auprc"],
        "dev_f1_05": metrics["at_0_5"]["f1_macro"],
        "dev_f1_tuned": metrics["at_val_tuned"]["f1_macro"],
    }


def registered(arena: Path) -> dict:
    """Check every eligible lineage row, including the dominated candidates."""
    reports = {}
    seen = set()
    with (arena / "lineage.csv").open(encoding="utf-8", newline="") as fp:
        rows = csv.DictReader(fp)
        if rows.fieldnames != list(record_run.FIELDS):
            raise ValueError("Unexpected lineage schema")
        for row in rows:
            name = row["name"]
            if (None in row or None in row.values() or not re.fullmatch("[A-Za-z0-9_-]+", name)
                    or name.casefold() in seen):
                raise ValueError(f"Malformed or duplicate lineage row: {name}")
            seen.add(name.casefold())
            if name.endswith("_block"):
                continue
            r = json.loads((arena / name / "metrics.json").read_text(encoding="utf-8"))
            if (r["split"] != "dev" or r["n"] != DEV_N or r["classes"] != list(SUPERCLASS_NAMES)
                    or r["label_order_sha256"] != {"fit": FIT_SHA, "dev": DEV_SHA}):
                raise ValueError(f"{name}: wrong split, classes or label order")
            scores = _scores(r)
            sizes = [r[key] for key in FILES]
            if (any(type(v) not in (float, int) or not 0 <= v <= 1 for v in scores.values())
                    or any(type(v) is not int or v <= 0 for v in (*sizes, r["deployment_bytes"]))
                    or sum(sizes) != r["deployment_bytes"]
                    or not math.isfinite(r["cpu_p95_ms"]) or r["cpu_p95_ms"] < 0
                    or not re.fullmatch("[a-f0-9]{64}", r["weights_sha256"])):
                raise ValueError(f"{name}: invalid metrics, latency, digest or deployment bytes")
            if (any(float(row[k]) != v for k, v in scores.items())
                    or float(row["cpu_p95_ms"]) != r["cpu_p95_ms"]
                    or int(row["deployment_bytes"]) != r["deployment_bytes"]
                    or row["weights_sha256"] != r["weights_sha256"]):
                raise ValueError(f"{name}: lineage and metrics disagree")
            reports[name] = r
    return reports


def select(reports, full):
    """Keep coincident points on the frontier. Break selection ties by name."""
    size = {n: r["deployment_bytes"] for n, r in reports.items()}
    score = {n: r["metrics"]["threshold_free"]["macro_auroc"] for n, r in reports.items()}
    frontier = sorted(n for n in reports if not any(
        size[m] <= size[n] and score[m] >= score[n]
        and (size[m] < size[n] or score[m] > score[n]) for m in reports
    ))
    frontier.sort(key=size.get)
    if full not in frontier or size[full] >= 64_000_000:
        raise ValueError("Full must be a registered frontier point below 64,000,000 B")

    def best(limit, tier):
        options = [n for n in frontier if size[n] < limit]
        if not options:
            raise ValueError(f"No eligible {tier} policy")
        return min(options, key=lambda n: (-score[n], size[n], n))

    tiers = {"Micro": best(16_000, "Micro"),
             "Compact": best(min(size[full], 2_000_000), "Compact"), "Full": full}
    if len(set(tiers.values())) != 3:
        raise ValueError("The three deployment tiers must be distinct")
    return frontier, tiers


def _policy(name):
    return Path("policies/seed_v0") if name == SEED else Path("results/cache/sources") / name


def _replay(root, name, report):
    run = root / "results/cache" / name
    verified = record_run.verify(run, root / _policy(name))
    # A fresh evaluation can have different latency on the same hardware.
    verified["cpu_p95_ms"] = report["cpu_p95_ms"]
    if verified != report:
        raise ValueError(f"{name}: cached evaluation differs from registration")
    for key, file in FILES.items():
        if (run / file).stat().st_size != report[key]:
            raise ValueError(f"{name}: incorrect byte count for {file}")
    thresholds = np.load(run / "thresholds.npy", allow_pickle=False)
    tuned = report["metrics"]["at_val_tuned"]["thresholds"]
    if not np.array_equal(thresholds, [tuned[c] for c in SUPERCLASS_NAMES]):
        raise ValueError(f"{name}: thresholds differ from registration")


def _commands(name):
    if name == "seed_univariate":
        yield "python -B -m scripts.build_seed_control"
    elif name != SEED:
        branch = name.removesuffix("_pruned")
        builder = "build_candidate" if branch in FAMILIES else "build_round"
        prune = " --prune" if branch != name else ""
        yield f"python -B -m scripts.{builder} {branch}{prune}"
    yield f"python -B -m harness.evaluate_policy {_policy(name).as_posix()} --save {name}"


def _render(reports, frontier, tiers):
    lines = [
        "# Track A 部署体积与开发集表现", "",
        f"从[谱系表](lineage.csv)核对了 {len(reports)} 个候选，排除仅用于归因的 `_block` 对照。"
        "选择使用未舍入的 Fold 9 Macro-AUROC。候选同分时依次选部署更小、名称字典序靠前者。", "",
        "## 三个部署档位", "",
        "Full 使用最终晋级策略，须小于 64,000,000 B。Compact 在小于 Full 且小于 2,000,000 B 的前沿点中择优。"
        "Micro 在小于 16,000 B 的前沿点中择优。每档单独推理。", "",
        "| 档位 | 策略 | fit 留一 AUROC | dev AUROC | dev AUPRC | F1 @0.5 | 调阈值 F1 | CPU P95 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tier, name in tiers.items():
        r = reports[name]
        values = " | ".join(f"{v:.8f}" for v in _scores(r).values())
        lines.append(f"| {tier} | [{name}]({name}/metrics.json) | {values} | {r['cpu_p95_ms']} |")
    lines += [
        "", "指标均为宏平均。含 PCA/GMM 词典的策略在留一时固定整个 fit 拟合的词典。"
        "CPU P95 沿用原登记值，后台负载会影响延迟。Fold 9 用于结构选择和调阈值，不能替代独立终测。", "",
        "| 档位 | 策略 | 推理源码 B | 参数 B | 阈值 B | 部署合计 B |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for tier, name in tiers.items():
        sizes = " | ".join(f"{reports[name][k]:,}" for k in (*FILES, "deployment_bytes"))
        lines.append(f"| {tier} | {name} | {sizes} |")
    lines += [
        "", "## 全部非支配点", "",
        "若另一策略部署体积不增、AUROC 不降且至少一项严格改善，则该候选被支配。相同坐标均保留。", "",
        "| 策略 | 部署 B | dev Macro-AUROC |", "| --- | ---: | ---: |",
    ]
    for name in frontier:
        r = reports[name]
        lines.append(f"| [{name}]({name}/metrics.json) | {r['deployment_bytes']:,} "
                     f"| {_scores(r)['dev_auroc']:.8f} |")
    replay = f"python -B -m scripts.pareto {tiers['Full']}"
    lines += [
        "", "## 复现", "",
        f"已有三个档位的缓存时，在仓库根目录运行 `{replay}`。"
        "脚本核对源码、参数、阈值、文件大小、标签顺序、留一及开发集指标。", "",
        "在无缓存的工作副本中，先按[评测说明](../harness/README.md)准备环境，再执行以下命令。", "",
        "```powershell",
    ]
    for name in tiers.values():
        lines.extend(_commands(name))
    lines += [replay, "```", ""]
    return "\n".join(lines)


def summarize(full, *, root=record_run.ROOT):
    arena = root / "arena"
    reports = registered(arena)
    frontier, tiers = select(reports, full)
    for name in tiers.values():
        _replay(root, name, reports[name])
    path = arena / "pareto.md"
    path.write_text(_render(reports, frontier, tiers), encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", help="Final tournament champion")
    print(summarize(parser.parse_args().full))
