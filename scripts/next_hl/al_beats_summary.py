"""Aggregate AL registration diagnostics on grouped fit, with outer-training cutoffs."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import observe, warp
from .ai_level import _paired, _standard
from .ak_beats_summary import _cuts, _group
from .al_beats import (
    ROWS, TOL, _al_interpolate, _al_offsets, _lead_time, _shape, _spatial, _windows,
)
from .c_cube import publish
from .constraint_pairs import _load
from .split import FOLDS


COUNTS = ("edge0", "edge1", "edge_any", "clip0", "clip1", "clip_any", "clip_both", "edge_clip")
CLOCK = ("start_sd", "end_sd", "width", "width_sd", "mid_sd", "edge_rate", "clip_rate",
         "lost", "shift_ms", "stretch_ms", "shift_share", "mid_match", "mid_other",
         "span_match", "span_other", "start_in", "end_in")
SHAPE = ("amp", "top", "reduction", "other", "advantage", "angle", "cosine", "delta_angle",
         "flip_angle", "base_angle", "delta2")
REPEAT = tuple(f"{split}_{k}" for split in ("odd", "half") for k in
               ("same", "aligned", "change", "other", "flip", "raw_time", "raw_wrong", "reg_time", "reg_wrong"))
SMALL = ("angle", "edge_rate", "clip_rate", "shift_ms", "stretch_ms", "shift_share",
         "reduction", "other", "odd_same", "odd_aligned", "odd_change", "odd_other", "odd_reg_time")
JOINT = ("gap_ms", *(f"{tag}_{k}" for tag in ("raw", "reg", "wrong") for k in ("same", "other", "lead")),
         *(f"{split}_{tag}_{k}" for split in ("odd", "half") for tag in ("raw", "reg")
           for k in ("across", "pair", "broken")))
HEADS = ("ALsame", "AC", "AL", "ALshift", "ALflip", "ALq", "ALr")
CONTROLS = ("Q_amp", "R_amp", "beats", "bpm", "noise", "offset", "drift", "Q_width", "R_width")
FIELDS = ("gap_ms", "reg_same", "reg_other", "Q_angle", "R_angle", "Q_reduction", "R_reduction",
          "odd_Q_reg_time", "odd_R_reg_time", "odd_reg_across", "odd_reg_pair", "odd_reg_broken")


def _crossed(a, b, shift=0):
    """Q odd vs R even and Q even vs R odd. Shift values together with their mask."""
    return sum(_spatial(a[t][0], tuple(np.roll(v, shift) for v in b[1-t][1])) for t in (0, 1))/2


def _locations(q, r):
    rows = {"all": [], "interior": []}
    for j in (0, 1):
        x, y = (_al_interpolate(v, _al_offsets(v)) for v in (q[j::2], r[j::2]))
        for key, a, b in (("all", x[:, 8:], y[:, :6]), ("interior", x[:, 8:-1], y[:, 1:6])):
            rows[key].append(_shape((_lead_time(a), _lead_time(b))))
    return rows


def _sample(data, fold):
    """Check endpoint and fixed lead-order effects on an evenly spaced subset."""
    waves = observe.raw_data()
    groups = []
    for i in FOLDS:
        pool = np.flatnonzero((fold == i) & (data["beats"] >= 10))
        ids = pool[np.linspace(0, len(pool)-1, 128, dtype=int)]
        rows = []
        for j in ids:
            q, r, _, _ = _windows(waves[j])
            if len(q) != data["beats"][j]:
                raise ValueError("Changed sample support")
            rows.append(_locations(q, r))
        sums = {}
        for key in ("all", "interior"):
            a = [item[key] for item in rows]
            values = np.array([[_crossed(x, x), _crossed(x, x, 6), _crossed(x, a[(j+64) % 128])]
                               for j, x in enumerate(a)])
            if key == "all":
                np.testing.assert_allclose(values[:, 0], data["odd_reg_across"][ids], atol=1e-12, rtol=0)
            keep = np.isfinite(values).all(1)
            sums[key] = dict(n=int(keep.sum()), sums=values[keep].sum(0).tolist())
        groups.append(sums)
    return groups


def _matches(data, y, fold, locks):
    """For each positive match one correct and one incorrect ordering across all AL arms."""
    v = np.column_stack([data[k] for k in CONTROLS])
    u = np.column_stack([data[k] for k in FIELDS])
    ok = np.isfinite(v).all(1) & np.isfinite(u).all(1) & (data["beats"] >= 10)
    # Repeated negatives are counted repeatedly. No independent-pair inference.
    def panel(rows, raw, values):
        p, a, b = rows.T
        ans = dict(n=len(p), negatives=len(np.unique([a, b])),
                   gaps=[float(np.abs(raw[p, 0]-raw[x, 0]).sum()) for x in (a, b)])
        for name, m in zip(FIELDS, values.T, strict=True):
            left, right = (abs(m[p]-m[i]) for i in (a, b))
            ans[name] = [float(m[x].sum()) for x in (p, a, b)] + [
                float((right < left).sum()+.5*(right == left).sum()),
                float((m[b] > m[a]).sum()+.5*(m[b] == m[a]).sum())]
        return ans
    out = {}
    for i in FOLDS:
        val = fold == i
        labels = y[val].astype(bool)
        raw = _load(HEADS, i, labels.shape, locks)[0].transpose(1, 0, 2)
        controls = _standard(v, ~val & ok)[val]
        for name, j, pool in (("STTC_MI", 2, labels[:, 1]), ("HYP_no_STTC", 4, ~labels[:, 2])):
            p, n = [np.flatnonzero(ok[val] & pool & flag) for flag in (labels[:, j], ~labels[:, j])]
            rows = _paired(p, n, labels, raw[:, :, j], controls)
            out.setdefault(name, []).append(panel(rows, raw[:, :, j], u[val]))
            if j == 4:
                keep = labels[rows[:, 0], 3] & ~labels[rows[:, 0], 1]
                out.setdefault("HYP_CD", []).append(panel(rows[keep], raw[:, :, j], u[val]))
    return dict(heads=list(HEADS), controls=list(CONTROLS), fields=list(FIELDS), groups=out)


def summarize(data, error, y, fold):
    n = data["beats"]
    good, repeat = n >= 5, n >= 10
    if (not 0 <= error < TOL or not np.array_equal(data["fold"], fold) or len(n) != 17072
            or n.sum() != 195714 or n[good].sum() != 195667 or good.sum() != 17033
            or (n > 0).sum() != 17054 or repeat.sum() != 13309):
        raise ValueError("AL fit support or replay mismatch")
    np.testing.assert_allclose(data["Q_end_sd"], data["R_start_sd"], rtol=0, atol=1e-12)
    labels = y.astype(bool)
    common = ("beats", "detected", "bpm", "noise", "offset", "drift")
    out = dict(split="fit", records=len(n), beats=int(n.sum()), supported=int((n > 0).sum()),
               registered=int(good.sum()), registered_beats=int(n[good].sum()), repeat=int(repeat.sum()),
               max_error=float(error), common=_group(data, good, common), blocks={})
    stable = repeat & (data["bpm"] >= 60) & (data["bpm"] <= 90)
    cuts, cells = {}, {}
    for name in ("Q_amp", "R_amp", "noise", "offset", "drift", "bpm"):
        cells[name], cuts[name] = _cuts(data[name], fold, good)
        if np.any(cells[name][good] == -1):
            raise ValueError("Missing stratification measure")
    for key in ("noise", "drift"):
        stable &= cells[key] <= 1
    for side in "QR":
        stable &= data[side+"_top"] <= .5
    out["cuts"] = cuts
    groups = dict(eligible=good, stable=stable, short=good & ~repeat,
                  HYP_CD=good & labels[:, 4] & labels[:, 3] & ~labels[:, 1] & ~labels[:, 2],
                  STTC_MI=good & labels[:, 2] & labels[:, 1])
    out["joint"] = {name: _group(data, mask, JOINT) for name, mask in groups.items()}
    out["joint"]["folds"] = [_group(data, good & (fold == i), JOINT) for i in FOLDS]
    for side in "QR":
        x = {name: data[side+"_"+name] for name in CLOCK+SHAPE+COUNTS}
        x.update({k: data[k.replace("_", "_"+side+"_", 1)] for k in REPEAT})
        all_keys = CLOCK+SHAPE+REPEAT
        stats = {name: _group(x, mask, all_keys) for name, mask in groups.items()}
        stats["counts"] = {name: int(x[name][good].sum()) for name in COUNTS}
        stats["counts"].update(edge_records=int((x["edge_any"] > 0).sum()),
                               fixed_mid=int((x["mid_sd"] == 0).sum()),
                               fixed_width=int((x["width_sd"] == 0).sum()))
        stats["delta_ss"] = float(x["delta2"][good].sum())
        stats["folds"] = [_group(x, good & (fold == i), all_keys) for i in FOLDS]
        for key in (side+"_amp", "noise", "offset", "drift", "bpm"):
            for j in range(4):
                stats[f"{key}_{j}"] = _group(x, cells[key] == j, SMALL)
        for j in range(4):
            stats[f"stable_amp_{j}"] = _group(x, stable & (cells[side+"_amp"] == j), SMALL)
        for key, test in (("edge", x["edge_any"] > 0), ("top", x["top"] > .5),
                          ("repeat", repeat), ("width", x["width_sd"] > 0)):
            for j in range(2):
                stats[f"{key}_{j}"] = _group(x, good & (test == bool(j)), SMALL)
        out["blocks"][side] = stats
    return out


def run():
    locks = warp.locked()
    y, fold = observe.index()
    with np.load(ROWS, allow_pickle=False) as saved:
        data = {k: saved[k] for k in saved.files if k != "max_error"}
        error = float(saved["max_error"])
    out = summarize(data, error, y, fold)
    out["matches"] = _matches(data, y, fold, locks)
    out["sample"] = _sample(data, fold)
    publish("al_beats", out)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
