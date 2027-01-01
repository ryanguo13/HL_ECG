"""Replay one saved seed_v0 dev run and write an anonymous paired error ledger."""

from __future__ import annotations

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

import numpy as np
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from harness.data_vault import DataVault, LEAD_NAMES
from harness.metrics import compute_thresholded_metrics
from policies.interface import CLASSES

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache"
OUTPUT = ROOT / "arena" / "seed_v0"
FLAGS = ("flat", "extreme", "clipped")
QUALITY = (*FLAGS, "limb_residual_mv", "weight")
METHOD = (
    "每类按 p > 阈值判正。漏报取概率最低者，误报取概率最高者，平局取较小的 dev 序号。"
    "对照与错例判向相同、真值相反，参照与错例真值相同，二者均须在目标类判对。"
    "分别在两组中取最近邻。距离 d 是按 fit 均值和标准差标准化后各特征差的均方根，常量列分母为 1。"
    "概率差 g 是目标类概率之差的绝对值。"
)
CAUTION = (
    "当对照的 g 不大于参照时，若对照也更近或等距，暂查观察量缺失，否则暂查判别器混淆。"
    "其余情况证据不足。极端错例筛选、类别数量差异、特征相关性和标注误差均会影响近邻。"
    "这些配对只用于提出假设，不能证明临床病因或估计各机制的发生率。"
)


def _load_run(name: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Expected a plain saved run name")
    root = CACHE / name
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary["split"] != "dev" or summary["classes"] != list(CLASSES):
        raise ValueError("Expected a dev run in Track A class order")
    source = (root / "inference.py").read_bytes()
    weights = (root / "weights.npz").read_bytes()
    if (sha256(source).hexdigest() != summary["inference_sha256"]
            or sha256(weights).hexdigest() != summary["weights_sha256"]):
        raise ValueError("Source or parameter digest differs from the run summary")
    code = evaluator._compile("inference.py", source)
    artifact = evaluator._unpack(weights)
    t = np.load(root / "thresholds.npy", allow_pickle=False)
    with np.load(root / "dev.npz", allow_pickle=False) as saved:
        y, p = saved["y"], saved["p"]
    if (y.shape != (summary["n"], len(CLASSES)) or p.shape != y.shape
            or t.shape != (len(CLASSES),) or not np.isin(y, (0, 1)).all()
            or not all(np.all((v >= 0) & (v <= 1)) for v in (t, p))):
        raise ValueError("Invalid dev labels, probabilities or thresholds")
    with np.load(root / "fit_diagnostics.npz", allow_pickle=False) as saved:
        mean, scale = saved["feature_mean"], saved["feature_scale"]
    if (mean.ndim != 1 or not mean.size or scale.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Invalid fit feature normalization")
    return summary, code, artifact, y, p, t, mean, scale


def _vector(value, length):
    if (type(value) is not np.ndarray or value.shape != (length,)
            or value.dtype.kind not in "buif" or not np.isfinite(value).all()):
        raise ValueError("Expected a finite numeric observation vector")
    return value


def _replay(vault, code, artifact, y, p, dimension):
    x, labels = vault.load("dev")
    evaluator._validate_split(x, labels)
    if not np.array_equal(labels, y):
        raise ValueError("Saved labels differ from dev order")
    features = np.empty((len(x), dimension))
    scores = np.empty_like(p, dtype=np.float64)
    quality = {k: np.empty((len(x), 12), dtype=bool if k in FLAGS else float) for k in QUALITY}
    # Reuse the immutable evaluator's guarded in-memory loader and isolated ECGs.
    with threadpool_limits(limits=1), evaluator._modules(code) as package:
        names = tuple(package.inference.FEATURE_NAMES)
        if len(names) != dimension or any(type(n) is not str for n in names):
            raise ValueError("Expected one name for every fit feature")
        model = package.inference.Predictor(artifact)
        for i, row in enumerate(x):
            replayed, _ = evaluator._predict_one(model, row)
            if not np.array_equal(replayed, p[i]):
                raise ValueError(f"Probability replay mismatch at dev index {i}")
            sample = row.copy(order="C")
            sample.flags.writeable = False
            observed, raw, gates = model.observe(sample)
            features[i] = _vector(observed, dimension)
            scores[i] = _vector(raw, len(CLASSES))
            for key, out in quality.items():
                out[i] = _vector(gates[key], 12)
    return names, features, scores, quality


def _nearest(mask, i, z, prob, score):
    candidates = np.flatnonzero(mask)
    if not len(candidates):
        return None
    distances = np.sqrt(np.mean((z[candidates] - z[i]) ** 2, axis=1))
    pos = int(np.argmin(distances))
    j = int(candidates[pos])
    return {
        "dev_index": j,
        "distance": float(distances[pos]),
        "probability_gap": float(abs(prob[j] - prob[i])),
        "raw_gap": float(abs(score[j] - score[i])),
    }


def _hypothesis(control, reference):
    if control is None or reference is None:
        return "证据不足", "没有同时找到两类正确近邻。"
    if control["probability_gap"] > reference["probability_gap"]:
        return "证据不足", "异真值对照虽判向相同，但目标概率差更大。"
    if control["distance"] <= reference["distance"]:
        return "观察量缺失", "异真值对照在特征和目标概率上都至少与同真值参照一样接近。"
    return "判别器混淆", "同真值参照的特征更近，但目标概率没有更近。"


def _pair(column, kind, y, p, predicted, raw, z, names):
    truth, decision = y[:, column].astype(bool), predicted[:, column]
    prob, score = p[:, column], raw[:, column]
    case = {"class": CLASSES[column], "kind": kind}
    missed = kind == "FN"
    errors = np.flatnonzero((truth != decision) & (truth == missed))
    if not errors.size:
        return {**case, "error_index": None}
    i = int(errors[np.argmin(prob[errors] if missed else -prob[errors])])
    correct = truth == decision
    control = _nearest(correct & (truth != truth[i]), i, z, prob, score)
    reference = _nearest(correct & (truth == truth[i]), i, z, prob, score)
    hypothesis, reason = _hypothesis(control, reference)
    differences = []
    if control is not None:
        j = control["dev_index"]
        order = np.argsort(-np.abs(z[i] - z[j]), kind="stable")
        for k in order[:5]:
            differences.append({"feature": names[k], "error_z": float(z[i, k]),
                                "control_z": float(z[j, k])})
    return {
        **case, "error_index": i, "control": control, "reference": reference,
        "hypothesis": hypothesis, "reason": reason, "largest_feature_gaps": differences,
    }


def build_ledger(name: str, *, vault=None) -> dict:
    summary, code, artifact, y, p, thresholds, mean, scale = _load_run(name)
    names, x, raw, quality = _replay(
        DataVault() if vault is None else vault, code, artifact, y, p, len(mean)
    )
    tuned = compute_thresholded_metrics(y, p, thresholds)
    if tuned["per_class"] != summary["metrics"]["at_val_tuned"]["per_class"]:
        raise ValueError("Thresholds or confusion counts differ from saved metrics")
    z = (x - mean) / scale
    predicted = p > thresholds
    cases = [_pair(c, kind, y, p, predicted, raw, z, names)
             for c in range(len(CLASSES)) for kind in ("FN", "FP")]
    selected = set()
    for case in cases:
        if case["error_index"] is not None:
            selected.add(case["error_index"])
            for group in ("control", "reference"):
                if case[group] is not None:
                    selected.add(case[group]["dev_index"])
    records = {
        str(i): {
            "truth": y[i].astype(int).tolist(), "predicted": predicted[i].astype(int).tolist(),
            "raw_scores": raw[i].tolist(), "probabilities": p[i].tolist(),
            "quality": {key: value[i].tolist() for key, value in quality.items()},
        } for i in sorted(selected)
    }
    return {
        "run": name, "split": "dev", "fold": 9, "n": len(y), "index_base": 0,
        "inference_sha256": summary["inference_sha256"], "weights_sha256": summary["weights_sha256"],
        "classes": list(CLASSES), "leads": list(LEAD_NAMES), "feature_count": len(mean),
        "thresholds": thresholds.tolist(), "per_class": tuned["per_class"],
        "method": METHOD, "limitation": CAUTION, "cases": cases, "records": records,
    }


def _plot(a, b, marker, low=0.0, high=1.0):
    """Common horizontal axis. Separate tracks keep coincident values visible."""
    def pos(value):
        return 5 + 150 * (value - low) / (high - low)

    return (
        '<svg viewBox="0 0 160 18" aria-hidden="true">'
        '<path d="M5 9H155" stroke="#d5dee3" stroke-width="3"/>'
        f'<path d="M{pos(marker):.1f} 0v18" stroke="#52636c" stroke-dasharray="3 2"/>'
        f'<circle cx="{pos(a):.1f}" cy="5" r="4" fill="#bd441c"/>'
        f'<rect x="{pos(b)-3.5:.1f}" y="9" width="7" height="7" fill="#007467"/></svg>'
    )


def _quality(row):
    q = row["quality"]
    notes = []
    for key, title in zip(FLAGS, ("平坦", "极值", "削顶")):
        affected = [lead for lead, flag in zip(LEAD_NAMES, q[key]) if flag]
        if affected:
            notes.append(title + " " + "、".join(affected))
    reduced = [f"{lead} ×{w:.2f}" for lead, w in zip(LEAD_NAMES, q["weight"]) if w < 1]
    notes.append("降权 " + "、".join(reduced) if reduced else "未降权")
    notes.append(f"肢体导联最大残差 {max(q['limb_residual_mv'][:6]):.4f} mV")
    return " · ".join(notes)


def _card(case, data):
    label, kind, i = case["class"], case["kind"], case["error_index"]
    title = f'{label}　{"漏报" if kind == "FN" else "误报"} · {kind}'
    head = f'<article id="{label}-{kind}"><h2>{title}</h2>'
    if i is None:
        return head + "<p>本类没有该方向的错误。</p></article>"
    control, ref = case["control"], case["reference"]
    if control is None:
        return head + f"<p>错例 #{i} 缺少同判向的正确对照。详情见程序账本。</p></article>"
    j = control["dev_index"]
    a, b = data["records"][str(i)], data["records"][str(j)]
    body = [head, '<div class="pair">']
    for title, index, row in (("● 错例", i, a), ("■ 对照", j, b)):
        truth, pred = ("、".join(c for c, bit in zip(CLASSES, row[k]) if bit) or "无"
                       for k in ("truth", "predicted"))
        body.append(f"<section><b>{title} #{index}</b>　真值 {truth} → 判为 {pred}"
                    f"<p>{_quality(row)}</p></section>")
    body.append('</div><div class="pair"><section><h3>五类输出 · 虚线为判正阈值</h3>'
                '<table><tr><th>类别</th><th>原始分数</th><th>概率</th><th>0 至 1</th></tr>')
    for k, name in enumerate(CLASSES):
        p, q = a["probabilities"][k], b["probabilities"][k]
        s, t = a["raw_scores"][k], b["raw_scores"][k]
        body.append(f'<tr class="{"focus" if name == label else ""}"><th>{name}</th>'
                    f"<td>{s:.3f} / {t:.3f}</td><td>{p:.3f} / {q:.3f}</td>"
                    f'<td>{_plot(p, q, data["thresholds"][k])}</td></tr>')
    gaps = case["largest_feature_gaps"]
    bound = max(1.0, *(abs(g[k]) for g in gaps for k in ("error_z", "control_z")))
    body.append("</table></section><section><h3>差异最大的特征 · 虚线为 fit 均值</h3>"
                f"<table><tr><th>特征</th><th>标准分</th><th>±{bound:.2f}</th></tr>")
    for g in gaps:
        u, v = g["error_z"], g["control_z"]
        body.append(f'<tr><th>{escape(g["feature"])}</th><td>{u:.2f} / {v:.2f}</td>'
                    f"<td>{_plot(u, v, 0, -bound, bound)}</td></tr>")
    body.append('</table></section></div><div class="evidence">')
    for title, match in (("异真值对照", control), ("同真值参照", ref)):
        if match is not None:
            body.append(f'<span>{title} #{match["dev_index"]}　d {match["distance"]:.3f}'
                        f'　g {match["probability_gap"]:.4f}</span>')
    body.append(f'</div><p><strong>暂定 · {case["hypothesis"]}</strong>　{case["reason"]}</p></article>')
    return "".join(body)


_STYLE = """
*{box-sizing:border-box}body{margin:auto;padding:32px 4%;max-width:1320px;background:#f3f6f7;
color:#173240;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header,article{background:white;padding:22px 26px;margin-bottom:18px;border:1px solid #d8e3e5;border-radius:12px}
header{border-top:5px solid #007467}h1,h2,h3,p{margin:0 0 10px}h1{font-size:26px}h2{font-size:20px}
h3{font-size:14px;color:#586871}p,small{font-size:14px;color:#495f69}article>p:last-child{margin:0}
small{letter-spacing:.05em}a,strong,b{color:#007467}section:first-child b,em{color:#bd441c;font-style:normal}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;border-bottom:1px solid #e6ecef;
padding:5px 4px;white-space:nowrap}th:first-child{text-align:left}th{font-weight:600}svg{display:block;width:100%;
min-width:78px;height:20px}article td:last-child{width:32%}.focus{background:#edf5f6}.pair{display:grid;
grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 26px}section,.matrix{overflow:auto}
.matrix{margin:18px 0}.evidence{display:flex;gap:6px 28px;flex-wrap:wrap;margin:16px 0 10px;
background:#edf5f6;border-radius:6px;padding:8px 12px;font-size:14px}
@media(max-width:1050px){.pair{grid-template-columns:1fr}header,article{padding:16px}body{padding:12px}}
@media print{article,header{break-inside:avoid}body{background:white;padding:0}section,.matrix{overflow:visible}}
"""


def render_html(data):
    output = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>seed_v0 · Fold 9 错例与对照</title><style>{_STYLE}</style><body><header>',
        f'<small>TRACK A　/　{escape(data["run"])}　/　FOLD 9</small>',
        '<h1>五类漏报与误报的近邻对照</h1>',
        f'<p>已逐条重放 {data["n"]:,} 条 dev 记录，五类概率与缓存完全一致。'
        f'序号从 0 开始。以下比较使用 {data["feature_count"]} 个特征。</p>',
        '<div class="matrix"><table><tr><th>类别</th><th>阈值</th><th>真阴性 TN</th>'
        '<th>误报 FP</th><th>漏报 FN</th><th>真阳性 TP</th><th>F1</th></tr>',
    ]
    for label, m in data["per_class"].items():
        output.append(f'<tr><th>{label}</th><td>{m["threshold"]:.3f}</td><td>{m["tn"]}</td>'
                      f'<td><a href="#{label}-FP">{m["fp"]}</a></td>'
                      f'<td><a href="#{label}-FN">{m["fn"]}</a></td>'
                      f'<td>{m["tp"]}</td><td>{m["f1"]:.3f}</td></tr>')
    output.append('</table></div><p>点击误报或漏报数量查看配对。图表与数字均按'
                  ' <em>● 错例</em> / <b>■ 对照</b> 排列。</p>'
                  f'<p>{escape(METHOD)}</p><p>{CAUTION}</p></header>')
    output.extend(_card(case, data) for case in data["cases"])
    return "\n".join(output) + "\n</body></html>\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name", help="Run previously saved by harness.evaluate_policy --save")
    data = build_ledger(parser.parse_args(argv).run_name)
    ledger = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    html = render_html(data)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "program_ledger.json").write_text(ledger + "\n", encoding="utf-8", newline="\n")
    (OUTPUT / "diagnostics.html").write_text(html, encoding="utf-8", newline="\n")
    print(f'Verified {data["n"]} dev predictions. Wrote paired diagnostics to {OUTPUT}')


if __name__ == "__main__":
    main()
