"""Inspect baseline, gap and sustained voltage on existing grouped-fit errors only."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth
from policies.candidates.next_i.features import _i_windows
from . import nested, observe, replicate, replicate_design, innovation, allocation, passage
from .af_threshold import _arm
from .an_local import _triples
from .ao_wave import _groups
from .c_cube import publish
from .split import FOLDS


def _rms(x):
    return np.sqrt(np.mean(x*x))


def _agreement(x):
    a, b = (np.median(part, axis=0).ravel() for part in (x[::2], x[1::2]))
    return a @ b / max(1e-20, np.linalg.norm(a)*np.linalg.norm(b))


def _measure(bridge, drift, ref, start, width, late, clipped, noise):
    """Bridge includes the final QRS sample and the first I sample, 22 ms apart."""
    chord = np.linspace(bridge[:, 0], bridge[:, -1], bridge.shape[1], axis=1)
    curvature = bridge[:, 1:-1] - chord[:, 1:-1]
    level = bridge.mean(axis=1)
    center = level - ref
    slope = bridge[:, -1] - bridge[:, 0]
    return dict(
        beats=len(level), width_ms=2*np.median(width), overlap=np.mean(start < 41),
        cut=np.mean(clipped), drift=_rms(drift-np.median(drift, 0)), noise=noise,
        base_gap=_rms(np.median(ref, 0)), gap=_rms(np.median(level, 0)),
        gap_cos=_agreement(level), local_cos=_agreement(center),
        local=_rms(np.median(center, 0)), delta=_rms(np.median(slope, 0)),
        delta_cos=_agreement(slope), chord=_rms(np.median(curvature, 0)),
        chord_cos=_agreement(curvature), tail=_rms(np.median(late, 0)),
        tail_cos=_agreement(late), end_cos=_agreement(late-level),
        opposed=np.mean(np.median(level, 0)*np.median(center, 0) < 0))


def _sample(wave):
    x = np.asarray(wave, dtype=np.float64, order="C")
    ok, c = _a_detect(x)
    if c.size == 0:
        return None
    sig = _a_smooth(np.where(ok[:, None], x, 0.), 3, axis=1)
    beats = np.ascontiguousarray(sig[:, c[:, None] + np.arange(-80, 81)].transpose(1, 0, 2))
    base = beats[:, :, 25:41].mean(axis=2)
    bounds = _a_bounds(beats-base[..., None], ok)
    keep, a, b = _i_windows(c, bounds)
    if len(a) < 5:
        return None
    start, end = bounds[keep].T
    onset = c[keep]-80+start
    ref = base[keep, 6:]
    local = sig[6:].T[onset[:, None]+np.arange(-16, 0)].mean(axis=1)
    bridge = sig[6:].T[a[:, None]+np.arange(-11, 1)]-ref[:, None, :]
    late = sig[6:].T[b[:, None]+np.arange(-5, 1)].mean(axis=1)-ref
    rr = np.diff(c)
    next_gap = np.r_[rr, np.median(rr)][keep]
    clipped = b < (a-10+np.minimum(200, np.floor(.55*next_gap)))
    return _measure(bridge, ref, local-ref, start, end-start, late, clipped, _rms(x[ok]-sig[ok]))


def _batch(ids):
    waves = observe.raw_data()
    with threadpool_limits(1):
        return [(int(i), _sample(waves[i])) for i in ids]


def _describe(items, use):
    out = {}
    for name in ("H", "H00", "H01", "H10", "H11", "S"):
        rows = [r for tag, r in items if tag == name and all(j in use for j in r)]
        if not rows:
            continue
        d = dict(n=len(rows))
        out[name] = d
        for key in use[rows[0][0]]:
            x = np.array([[use[j][key] for j in r] for r in rows])
            d[key] = dict(median=np.median(x, axis=0).tolist(),
                          closer=[int((v > 0).sum()) for v in (
                              abs(x[:, 0]-x[:, 2])-abs(x[:, 0]-x[:, 1]),
                              abs(x[:, 0]-x[:, 1])-abs(x[:, 0]-x[:, 2]))])
    return out


def audit():
    for module in (replicate, innovation, allocation, passage):
        module.locked()
    observe.verify_raw()
    y, fold = observe.index()
    beats = replicate_design.diagnostics(fold)[:, 0, 0, 0]
    items = []
    arms = ("ARbase", "AO", "AP", "AQ", "AR")
    for i in FOLDS:
        take = fold == i
        idx = np.flatnonzero(take)
        old = nested.t_matrix((i,), fold)[:, :583]
        morph = old[take] / np.where((sd := old[~take].std(0)) > 1e-10, sd, 1.)
        scores = np.stack([_arm(k, i)[0] for k in arms])
        labels = y[take].astype(bool)
        for tag, col, p, n in _groups(labels):
            for t in _triples(scores[:, :, col], p, n, labels, morph):
                items.append((tag, tuple(idx[list(t)])))
    ids = np.unique([j for _, r in items for j in r])
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(x for batch in pool.map(_batch, np.array_split(ids, 64)) for x in batch)
    for j, row in rows.items():
        if ((row is None) != (beats[j] < 5) or (row is not None and
                (row["beats"] != beats[j] or not np.isfinite(list(row.values())).all()))):
            raise ValueError("AR beat count drift or non-finite measurement")
    out = dict(arms=arms, endpoints=len(ids), matched=dict(
        order="positive, common error negative, common correct negative",
        count="closer counts in same negative order, ties excluded"))
    for key, mask in (("five", beats >= 5), ("ten", beats >= 10)):
        out[key] = _describe(items, {j: v for j, v in rows.items() if mask[j]})
    return out


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ar_level", audit())
