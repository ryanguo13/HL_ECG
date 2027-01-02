"""Summaries of AM replay and matched grouped-fit orderings. No row-level exports."""
import numpy as np
from threadpoolctl import threadpool_limits

from . import clock, observe
from .ai_level import _paired, _standard
from .am_beats import ROWS
from .c_cube import publish
from .constraint_pairs import _load
from .split import FOLDS

HEADS = ("AMbase", "AM", "AMturn", "AMabs", "AMq", "AMr", "AMoff")
CONTROLS = ("Q_amp", "R_amp", "beats", "bpm", "noise", "offset", "drift", "Q_width", "R_width",
            "Q_offset", "R_offset", "Q_power", "R_power", "Q_motion", "R_motion")
FIELDS = tuple(s+"_"+v for s in "QR" for v in (
    "concentration", "valley", "tail", "spread", "remove_top", "abs_diff", "length", "weak_share"))


def _panel(rows, values, raw):
    p, a, b = rows.T
    out = dict(n=len(p), negatives=len(np.unique([a, b])),
               gaps=[float(abs(raw[p]-raw[x]).sum()) for x in (a, b)])
    for name, v in zip(FIELDS, values.T, strict=True):
        diff = abs(v[p]-v[a])-abs(v[p]-v[b])
        out[name] = [float(v[k].sum()) for k in (p, a, b)] + [
            float((diff > 0).sum()+.5*(diff == 0).sum()),
            float((v[b] > v[a]).sum()+.5*(v[b] == v[a]).sum())]
    return out


def _matches(data, y, fold, locks):
    v = np.column_stack([data[k] for k in CONTROLS])
    u = np.column_stack([data[k] for k in FIELDS])
    ok = np.isfinite(v).all(1) & np.isfinite(u).all(1) & (data["beats"] >= 10)
    out = {}
    for i in FOLDS:
        val = fold == i
        labels = y[val].astype(bool)
        raw = _load(HEADS, i, labels.shape, locks)[0].transpose(1, 0, 2)
        controls = _standard(v, ~val & ok)[val]
        for name, j, pool in (("STTC_MI", 2, labels[:, 1]), ("HYP_no_STTC", 4, ~labels[:, 2])):
            p, n = [np.flatnonzero(ok[val] & pool & flag) for flag in (labels[:, j], ~labels[:, j])]
            rows = _paired(p, n, labels, raw[:, :, j], controls)
            out.setdefault(name, []).append(_panel(rows, u[val], raw[:, 0, j]))
            if j == 4:
                keep = labels[rows[:, 0], 3] & ~labels[rows[:, 0], 1]
                out.setdefault("HYP_CD", []).append(_panel(rows[keep], u[val], raw[:, 0, j]))
    return dict(heads=list(HEADS), controls=list(CONTROLS), fields=list(FIELDS), groups=out)


def _info(x):
    v = x[np.isfinite(x)]
    return [len(v), float(v.mean()), *np.quantile(v, [.5, .9]).tolist()] if len(v) else [0]


def _shape(data, mask, prefix):
    def col(k):
        return data[prefix+k][mask]
    out = {k[len(prefix):]: _info(data[k][mask]) for k in data if k.startswith(prefix)}
    out["joint"] = float(np.nansum(col("repeat_inner"))/np.sqrt(
        np.nansum(col("shape_energy"))*np.nansum(col("hold_energy"))))
    for name in ("clip", "motion", "length", "power", "abs_diff", "offset", "top"):
        out[name+"_relative_gap"] = float(2*np.nansum(col(name+"_gap"))/np.nansum(col(name+"_sum")))
    return out


def run():
    locks = clock.locked()
    y, fold = observe.index()
    with np.load(ROWS, allow_pickle=False) as saved:
        data = dict(saved)
    long = data["beats"] >= 10
    if (not np.array_equal(data["fold"], fold) or not data["max_error"] < 2e-10
            or long.sum() != 13309 or (data["beats"] >= 5).sum() != 17033):
        raise ValueError("AM replay support or fold drift")
    clean = long & (data["bpm"] >= 60.) & (data["bpm"] <= 90.)
    for i in FOLDS:
        for key in ("drift", "noise"):
            x = data[key]
            clean[fold == i] &= x[fold == i] <= np.median(x[long & (fold != i)])
    report = dict(error=float(data["max_error"]), clean=int(clean.sum()),
                  full={k: _info(v) for k, v in data.items() if k.startswith(("Q_", "R_"))},
                  splits={}, matches=_matches(data, y, fold, locks))
    for split in ("odd", "half"):
        for side in "QR":
            name = split+"_"+side
            prefix = name+"_"
            report["splits"][name] = dict(all=_shape(data, long, prefix),
                                          clean=_shape(data, clean, prefix),
                                          by_fold=[_info(data[prefix+"direction"][fold == i]) for i in FOLDS])
    publish("am_beats", report)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
