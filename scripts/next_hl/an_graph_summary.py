"""Fold-local comparisons and aggregate-only summaries of AN's existing blocks."""
import numpy as np

from harness.data_vault import LEAD_NAMES
from .ai_level import _paired, _standard
from .constraint_pairs import _load
from .split import FOLDS

HEADS = ("ANbase", "AN", "ANq", "ANr", "ANturn", "ANflat", "ANoff")
CONTROLS = ("beats", "bpm", "noise", "offset", "drift",
            *(s+"_"+k for s in "QR" for k in ("amp", "width", "motion", "clip_start", "clip_end", "power")))
FIELDS = tuple(s+"_"+k for s in "QR" for k in (
    "mean_share", "weak", "weak_output", "centroid", "degree", "code2", "align_rest", "flat_delta2"))


def _info(x):
    v = x[np.isfinite(x)]
    return [len(v), float(v.mean()), *np.quantile(v, [.5, .9]).tolist()] if len(v) else [0]


def _describe(data, prefix, mask):
    return {k[len(prefix):]: _info(v[mask]) for k, v in data.items()
            if k.startswith(prefix) and not k.startswith(prefix+"lead_")}


def _panel(data, side, mask):
    valid = mask & (data["beats"] >= 5)
    long = mask & (data["beats"] >= 10)
    def stat(k):
        return data[side+"_"+k][valid]
    def ratio(a, b):
        return float(stat(a).sum()/stat(b).sum())
    result = dict(n=int(mask.sum()), valid=int(valid.sum()), long=int(long.sum()),
                  common=ratio("mean2", "voltage2"), raw_common=ratio("mv_mean2", "mv2"),
                  aug_error=ratio("aug_error2", "mean2"), raw_aug_error=ratio("mv_aug_error2", "mv_mean2"),
                  center=ratio("flat2", "edge2"), turn_over_flat=ratio("turn2", "flat_delta2"),
                  own=ratio("own2", "voltage2"), other=ratio("other2", "voltage2"),
                  inner=ratio("inner", "voltage2"), output=ratio("output2", "voltage2"))
    for key in ("weak", "weak_voltage", "weak_edge", "weak_output", "align", "align_own", "align_other",
                "align_voltage", "align_rest", "degree", "amp", "width", "bound", "code2", "power",
                "clip_start", "clip_end"):
        result[key] = float(stat(key).mean())
    result["leads"] = {k: [float(stat(f"lead_{k}_{j}").mean()) for j in range(12)]
                       for k in ("degree", "weak", "own2", "other2", "inner", "output2")}
    for split in ("odd", "half"):
        def total(k):
            return float(data[split+"_"+side+"_"+k][long].sum())
        den = total("total2")
        part = {k: total(k)/den for k in ("voltage2", "graph2", "cross")}
        part["relative"] = den/total("energy2")
        for key in ("h", "mean", "rest", "local_diff", "chest_diff", "edge", "degree", "shape", "z",
                    "turn_delta", "flat_delta"):
            part[key] = float(np.nanmean(data[split+"_"+side+"_"+key][long]))
        for key in ("amp", "power", "motion", "clip_start", "clip_end", "code2"):
            part[key+"_relative_gap"] = 2*total(key+"_gap")/total(key+"_sum")
        result[split] = part
    return result


def _loss(raw, pos, neg):
    m = raw[pos, None]-raw[neg]
    return (m < 0).astype(float)+.5*(m == 0)


def _support(delta, before, p_ok, n_ok):
    """Count the four endpoint combinations even if neither endpoint can supply AN."""
    panels = {}
    for a, use_p in enumerate((~p_ok, p_ok)):
        for b, use_n in enumerate((~n_ok, n_ok)):
            cell = np.ix_(use_p, use_n)
            x = delta[cell]
            per_pos = x.sum(1)
            panels[f"{a}{b}"] = dict(pos=x.shape[0], neg=x.shape[1], pairs=x.size,
                                     over_base=float(before[cell].sum()),
                                     fixed=float(np.maximum(x, 0.).sum()),
                                     introduced=float(np.maximum(-x, 0.).sum()),
                                     net=float(x.sum()), top=float(per_pos.max(initial=0.)),
                                     bottom=float(per_pos.min(initial=0.)))
    return panels


def _change(raw, pos, neg, fields, cut):
    """Stratify by the positive endpoint. Retain the entire original negative pool."""
    base, an, q = [_loss(raw[:, j], pos, neg) for j in range(3)]
    delta = an-q
    net = delta.sum(1)
    usable = np.isfinite(fields).all(1)
    out = dict(pos=len(pos), neg=len(neg), pairs=len(pos)*len(neg),
               over_base=float((base-an).sum()), q_over_base=float((base-q).sum()),
               fixed=float(np.maximum(delta, 0).sum()), introduced=float(np.maximum(-delta, 0).sum()),
               net=float(net.sum()), missing=int((~usable[pos]).sum()),
               support=_support(delta, base-an, usable[pos], usable[neg]))
    out["strata"] = {}
    for name, column, threshold in zip(FIELDS, fields.T, cut, strict=True):
        x = column[pos]
        low = np.isfinite(x) & (x <= threshold)
        high = x > threshold
        out["strata"][name] = [int(low.sum()), float(net[low].sum()), int(high.sum()), float(net[high].sum())]
    return out


def _compare(rows, fields, base):
    p, a, b = rows.T
    result = dict(n=len(p), negatives=len(np.unique([a, b])),
                  gaps=[float(abs(base[p]-base[x]).sum()) for x in (a, b)])
    for key, x in zip(FIELDS, fields.T, strict=True):
        d = abs(x[p]-x[a])-abs(x[p]-x[b])
        result[key] = [float(x[v].sum()) for v in (p, a, b)] + [
            float(np.sum(d > 0)+.5*np.sum(d == 0)), float(np.sum(x[b] > x[a])+.5*np.sum(x[b] == x[a]))]
    return result


def _audit(data, y, fold, locks):
    fields = np.column_stack([data[k] for k in FIELDS])
    if not np.array_equal(np.isfinite(fields), np.broadcast_to(data["beats"][:, None] >= 5, fields.shape)):
        raise ValueError("AN graph eligibility mismatch")
    v = np.column_stack([data[k] for k in CONTROLS])
    ok = np.isfinite(fields).all(1) & np.isfinite(v).all(1) & (data["beats"] >= 10)
    groups = {}
    for i in FOLDS:
        valid = fold == i
        labels = y[valid]
        raw = _load(HEADS, i, labels.shape, locks)[0].transpose(1, 0, 2)
        cut = np.nanmedian(fields[~valid], axis=0)
        controls = _standard(v, ok & ~valid)[valid]
        for name, col, pool in (("STTC_MI", 2, labels[:, 1]), ("HYP_no_STTC", 4, ~labels[:, 2])):
            all_p, all_n = [np.flatnonzero(pool & flag) for flag in (labels[:, col], ~labels[:, col])]
            p, n = (x[ok[valid][x]] for x in (all_p, all_n))
            scores = raw[:, :, col]
            triples = _paired(p, n, labels, scores, controls)
            def add(key, pos, rows):
                part = _change(scores, pos, all_n, fields[valid], cut)
                part["matched"] = _compare(rows, fields[valid], scores[:, 0])
                groups.setdefault(key, []).append(part)
            add(name, all_p, triples)
            if col == 4:
                flag = ~labels[:, 1] & labels[:, 3]
                add("HYP_235", all_p[flag[all_p]], triples[flag[triples[:, 0]]])
    for key, before, after in (("STTC_MI", 40, -48), ("HYP_no_STTC", -584, 695), ("HYP_235", -293, 517)):
        if (sum(row["over_base"] for row in groups[key]) != before
                or sum(row["net"] for row in groups[key]) != after):
            raise ValueError("AN paired ranking changed")
    if sum(row["pos"] for row in groups["HYP_235"]) != 235 or groups["HYP_no_STTC"][4]["over_base"] != -552:
        raise ValueError("Changed HYP group or fold 4")
    return dict(heads=HEADS, fields=FIELDS, controls=CONTROLS, groups=groups)


def summarize(data, y, fold, locks, error):
    long = data["beats"] >= 10
    clean = long & (data["bpm"] >= 60.) & (data["bpm"] <= 90.)
    for i in FOLDS:
        for key in ("drift", "noise"):
            x = data[key]
            clean[fold == i] &= x[fold == i] <= np.median(x[long & (fold != i)])
    p = ~y[:, 2] & y[:, 4]
    rows = {"all": np.ones(len(y), bool), "clean": clean, "STTC_MI": y[:, 2] & y[:, 1],
            "HYP_no_STTC": p, "HYP_235": p & ~y[:, 1] & y[:, 3]}
    report = dict(error=error, leads=LEAD_NAMES, beats=int(data["beats"].sum()), short=int(np.sum(
        (data["beats"] > 0) & (data["beats"] < 5))), absent=int(np.sum(data["beats"] == 0)),
        full={}, panels={}, audit=_audit(data, y, fold, locks))
    for s in "QR":
        for prefix in (s, "odd_"+s, "half_"+s):
            report["full"][prefix] = _describe(data, prefix+"_", rows["all"])
        report["panels"][s] = {key: _panel(data, s, mask) for key, mask in rows.items()}
        for key in ("all", "STTC_MI", "HYP_no_STTC", "HYP_235"):
            report["panels"][s][key+"_folds"] = [_panel(data, s, rows[key] & (fold == i)) for i in FOLDS]
    return report
