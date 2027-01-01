"""Timing and stable ordering errors. No new policy feature or fit is computed."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import observe, scatter, steady
from .af_threshold import _arm
from .ai_level import _paired, _standard
from .ak_beats import ROWS
from .c_cube import publish
from .split import FOLDS

BASE = ("Q_amp", "R_amp", "beats", "bpm", "noise", "offset", "drift", "Q_width", "R_width")
MEASURES = ("mv_time", "mv_match", "mv_wrong", "time", "match", "wrong",
            "mid_sd", "width_sd", "top")
KEYS = BASE + tuple(b + "_" + k for b in "QR" for k in MEASURES)
HEADS = ("AKsame", "AC", "AJ", "AK", "AKdiag", "AKshift")


def _stats(rows, fields, raw):
    p, a, b = rows.T
    out = dict(n=len(p), negatives=len(np.unique([a, b])),
               gaps=[float(np.abs(raw[p, 0]-raw[x, 0]).sum()) for x in (a, b)])
    for name, m in fields.items():
        da, db = (np.abs(m[x]-m[p]) for x in (a, b))
        out[name] = dict(sums=[float(m[x].sum()) for x in (p, a, b)],
                         closer=float((db < da).sum() + .5*(db == da).sum()),
                         higher=float((m[b] > m[a]).sum() + .5*(m[b] == m[a]).sum()))
    return out


def _fold(y, v, fold, i):
    valid = fold == i
    ok = np.isfinite(v).all(1) & (v[:, BASE.index("beats")] >= 5)
    controls = _standard(v[:, :len(BASE)], ~valid & ok)[valid]
    fields = dict(zip(KEYS, v[valid].T, strict=True))
    for side in "QR":
        for prefix in ("", "mv_"):
            key = side + "_" + prefix
            fields[key+"excess"] = fields[key+"match"] - fields[key+"wrong"]
    yy = y[valid].astype(bool)
    scores = np.stack([_arm(name, i)[0] for name in HEADS], axis=1)
    panels = {}
    for name, j, pool in (("STTC_MI", 2, yy[:, 1]), ("HYP_no_STTC", 4, ~yy[:, 2])):
        raw = scores[:, :, j]
        p, n = [np.flatnonzero(pool & flag & ok[valid]) for flag in (yy[:, j], ~yy[:, j])]
        rows = _paired(p, n, yy, raw, controls)
        groups = dict(all=rows, clean=rows[((fields["Q_top"][rows] <= .5) &
                                             (fields["R_top"][rows] <= .5)).all(1)])
        if j == 4:
            groups["cd"] = rows[~yy[rows[:, 0], 1] & yy[rows[:, 0], 3]]
        panels[name] = {key: _stats(r, fields, raw) for key, r in groups.items()}
    return panels


def audit():
    scatter.locked()
    steady.locked()
    y, fold = observe.index()
    with np.load(ROWS, allow_pickle=False) as d:
        if (not np.array_equal(d["fold"], fold) or d["max_error"] >= 2e-10
                or d["beats"].sum() != 195714):
            raise ValueError("AK beat replay or row order changed")
        v = np.column_stack([d[k] for k in KEYS])
    return dict(heads=list(HEADS), controls=list(BASE), folds=[_fold(y, v, fold, i) for i in FOLDS],
                definitions="Grouped fit. One positive, one unanimously correctly ranked and one "
                "unanimously misranked negative with identical labels, in this order. Within fold, "
                "absolute same-head gaps <=.05 and ratio <=2. Sums, nearer to positive (closer), "
                "and higher than other negative (higher) for the wrong side. Ties count half. "
                "Clean drops triples with any single beat carrying >50% of Q or R residual energy.")


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ak_timing", audit())
