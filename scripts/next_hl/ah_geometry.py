"""Replay the four registered AH codes and reduce geometry to grouped-fit summaries."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import lag_design as design, observe
from .alignment_verify import _beats, TOL
from .c_cube import publish
from .lag_verify import _orders
from .order_ledger import _read
from .split import FOLDS


ARMS = ("AH", "AHrev", "AHjump", "AHsame")
SIDES = ("Q", "R")
STAGES = ("raw", "matched", "median", "B")
DISTANCES = ("AH_same", "rev_same", "jump_same", "AH_rev", "AH_jump", "even", "odd")
PROJECTION = ("M", "D", "A", "minus_2MD", "plus_2MA", "minus_2DA", "raw")
REPEAT = ("M", "D", "A", "D_jump", "A_jump", "AH", "AHrev", "AHjump")
STEPS = ("total", "parallel", "transverse", "undefined", "centered_parallel",
         "centered_transverse", "centered_undefined", "length_change", "angular",
         "incident_parallel", "reversing_parallel")
ERRORS = ("moment", "projection", "transpose", "energy", "match", "temporal_sum",
          "steps", "median", "B", "code")


def _energy(x):
    return np.sum(x*x, axis=(-2, -1))


def _max(x):
    return np.max(abs(x), initial=0.)


def _steps(x):
    """Scalar edge-energy ledger. Zero starting vectors have no local axis."""
    d = np.diff(x, axis=1)
    total = np.sum(d*d)

    def components(axis):
        start = axis[:, :-1]
        norm = np.sum(start*start, axis=2)
        dot = np.sum(d*start, axis=2)
        parallel = np.divide(dot**2, norm, out=np.zeros_like(norm), where=norm > 0)
        undefined = np.sum(d[norm == 0]**2)
        return parallel.sum(), total-parallel.sum()-undefined, undefined

    lengths = np.linalg.norm(x, axis=2)
    radial = np.sum(np.diff(lengths, axis=1)**2)
    angular = 2*(np.sum(lengths[:, :-1]*lengths[:, 1:])-np.sum(x[:, :-1]*x[:, 1:]))
    # At each interior phase, resolve both incident displacements on the *same* axis.
    mid = x[:, 1:-1]
    dot_in = np.sum(d[:, :-1]*mid, axis=2)
    dot_out = np.sum(d[:, 1:]*mid, axis=2)
    norm = np.sum(mid*mid, axis=2)
    incident = np.divide(dot_in**2+dot_out**2, norm, out=np.zeros_like(norm), where=norm > 0)
    return np.array([total, *components(x), *components(x-x.mean(1, keepdims=True)),
                     radial, angular, incident.sum(), incident[dot_in*dot_out < 0].sum()])


def _terms(c, x):
    """Compute signed lag projections by step differences, check by directed edges."""
    n = x.shape[1]
    mu = x.mean(1, keepdims=True)
    z = x-mu
    moment = x.swapaxes(1, 2) @ x/n
    w = c @ moment
    losses, turns, lags, steps = [], [], [], []
    for path in _orders(n):
        rows = z[:, path]
        step = np.diff(rows, axis=1)
        loss = step.swapaxes(1, 2) @ step/(2*n)
        edge = rows[:, :-1].swapaxes(1, 2) @ rows[:, 1:]
        turn = (edge-edge.swapaxes(1, 2))/(2*n)
        ends = rows[:, (0, -1)]
        lag = mu.swapaxes(1, 2) @ mu + (edge+.5*ends.swapaxes(1, 2) @ ends)/n
        losses.append(loss)
        turns.append(turn)
        lags.append(lag)
        steps.append(_steps(x[:, path]))
    loss, turn, lag, steps = map(np.stack, (losses, turns, lags, steps))
    d, a = c @ loss, c @ turn
    # Use the exact shared symmetric part and opposite skew for the two directions.
    trans = max(_max(loss[0]-loss[1]), _max(turn[0]+turn[1]), _max(lag[0].swapaxes(1, 2)-lag[1]))
    d[1], a[1] = d[0], -a[0]
    v = w-d+a
    err = dict(moment=_max(moment-loss+turn-lag), projection=_max(v-c @ lag), transpose=trans,
               steps=_max(steps[:, 0]-steps[:, 7]-steps[:, 8]))
    return w, d, a, v, steps, err


def _coherence(values):
    """Equal records, energy-weighted beat pairs within each record."""
    e = _energy(values).sum(1)
    num = _energy(values.sum(1))-e
    den = (values.shape[1]-1)*e
    return np.divide(num, den, out=np.full_like(e, np.nan), where=den > 0)


def _stage(values):
    """Include same-phase reference in final position for every stage."""
    f, r, j, w = values
    changes = np.stack([f-w, r-w, j-w, f-r, f-j, (f+r)/2-w, (f-r)/2])
    return np.r_[_energy(values).sum(1), _energy(changes).sum(1)]


def _block(y, x, stored):
    """All beat tensors are local to this call. No codes or per-record rows are saved."""
    c = (y-y.mean(1, keepdims=True))/np.sqrt(y.shape[1])
    w, d, a, v, steps, err = _terms(c, x)
    ew, ed, ea, ev = map(_energy, (w, d, a, v))
    terms = np.stack([np.broadcast_to(ew, ed.shape), ed, ea, -2*(w*d).sum((2, 3)),
                      2*(w*a).sum((2, 3)), -2*(d*a).sum((2, 3)), ev], axis=-1)
    err["energy"] = _max(terms[..., :-1].sum(-1)-ev)
    nw, nv = np.sqrt(ew), np.sqrt(ev)
    floor = np.maximum(nw/12, 1e-12)
    gain = nw/np.maximum(nv, floor)
    matched = v*gain[..., None, None]
    hit = nv < floor
    err["match"] = _max(_energy(matched)-ew*(nv/np.maximum(nv, floor))**2)
    # Near-cancellation is measured against the sum of component energies, before gain.
    base = ew+ed+ea
    close = (16*ev < base) & (base > 0)
    large = gain > 2
    flags = np.stack([np.sum(m, axis=1) for m in (close, large, hit)], axis=1)
    weight = np.stack([(m*ew).sum(1) for m in (close, large, hit)], axis=1)
    stable = _coherence(np.stack([w, d[0], a[0], d[2], a[2], *matched]))
    raw = np.concatenate([v, w[None]])
    beat = np.concatenate([matched, w[None]])
    err["temporal_sum"] = _max(beat.sum(2))
    med = np.median(beat, axis=1)
    scale = 1/np.sqrt(2*(_energy(med)+1/144))
    code = med*scale[:, None, None]
    err["B"] = _max(_energy(code)-_energy(med)/(2*_energy(med)+1/72))
    err["code"] = _max(code.reshape(4, -1)-stored)
    # A telescoping difference from AHsame. The median remainder is kept explicitly.
    dm, am, gm = np.median(np.stack([-d, a, matched-v]), axis=2)
    rem = med[:3]-med[3]-dm-am-gm
    parts = np.stack([dm, am, gm, rem])*scale[3]
    b = (scale[:3]-scale[3])[:, None, None]*med[:3]
    parts = np.concatenate([parts, b[None]])
    diff = code[:3]-code[3]
    err["median"] = _max(parts.sum(0)-diff)
    # Each dot divided by total squared change is a signed share, including cancellation.
    allocation = np.stack([_energy(parts), (parts*diff).sum((2, 3))], axis=-1)
    if not all(value < TOL for value in err.values()):
        raise ValueError(f"AH identity or stored code mismatch: {err}")
    stages = np.stack([_stage(z) for z in (raw, beat, med[:, None], code[:, None])])
    return dict(errors=np.array([err[k] for k in ERRORS]), steps=steps, projection=terms.sum(1),
                stability=stable, stages=stages, allocation=allocation, scale=scale,
                center=_energy(med.mean(axis=1, keepdims=True))*med.shape[1],
                gain=gain.T, flags=flags, weight=weight)


def _shard(job):
    key, ids, expected = job
    path = design.CACHE / (key+".npz")
    if observe.digest(path) != expected:
        raise ValueError("Changed AH shard")
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f["rows"], ids):
            raise ValueError("Changed AH row order")
        codes, valid, stats = f["codes"], f["valid"], f["stats"]
    design._check(codes, valid)
    design._check_stats(stats, valid)
    rows = []
    with threadpool_limits(1):
        for wave, ok, stored, diag in zip(observe.raw_data()[ids], valid, codes, stats, strict=True):
            u, r, _ = _beats(wave)
            if bool(len(u)) != ok or np.any(diag[..., 0] != len(u)):
                raise ValueError("AH beat support changed")
            if ok:
                b = r/np.sqrt(1+np.sum(r*r, axis=2, keepdims=True))
                q, rep = _block(u, b, stored[:, :192]), _block(b, u, stored[:, 192:])
                if _max(np.stack([z["gain"].max(0) for z in (q, rep)], axis=1)-diag[..., 9]) >= TOL:
                    raise ValueError("AH gain changed")
                rows.append(dict(beats=len(u), **{k: np.stack((q[k], rep[k]), axis=1 if k == "gain" else 0)
                                                  for k in q}))
    return ids[valid], {k: (np.concatenate if k == "gain" else np.asarray)([r[k] for r in rows])
                        for k in rows[0]} if rows else {}


def _replay(fold):
    manifest = observe.digest(design.MANIFEST)
    valid = design.support(fold)  # checks split, raw digest, training folds, sources and shards
    lock = json.loads(design.MANIFEST.read_bytes())
    if design.CODES != ARMS:
        raise ValueError("Different AH layout")
    jobs = [(k, ids, lock["hashes"][k]) for k, ids in observe.chunks(fold)]
    indices, pieces = [], []
    with ProcessPoolExecutor(3) as pool:
        for i, (ids, rows) in enumerate(pool.map(_shard, jobs), 1):
            if rows:
                indices.append(ids)
                pieces.append(rows)
            if i % 10 == 0:
                print("AH geometry", i, "/", len(jobs), flush=True)
    ids = np.concatenate(indices)
    if (not np.array_equal(np.sort(ids), np.flatnonzero(valid))
            or manifest != observe.digest(design.MANIFEST)):
        raise ValueError("Incomplete or changed AH replay")
    data = {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
    if len(data["gain"]) != data["beats"].sum():
        raise ValueError("AH beat count differs from the gain ledger")
    return ids, data


def _summary(data, keep, full=False):
    beat_mask = np.repeat(keep, data["beats"])
    row = dict(n=int(keep.sum()), beats=int(beat_mask.sum()), single=int((data["beats"][keep] == 1).sum()))
    for j, side in enumerate(SIDES):
        def get(name):
            return data[name][keep, j]

        stable = get("stability")
        g = data["gain"][beat_mask, j]
        s = get("scale")
        fields = ("steps", "projection", "stages", "allocation", "center", "flags", "weight")
        block = {k: get(k).sum(0).tolist() for k in fields}
        block.update(repeated=np.isfinite(stable).sum(0).tolist(), coherence=np.nanmean(stable, 0).tolist(),
                     max_gain=g.max(0).tolist(), mean_gain=g.mean(0).tolist(), mean_B=s.mean(0).tolist(),
                     mean_abs_gain_delta=float(abs(g[:, 0]-g[:, 1]).mean()),
                     mean_abs_B_delta=float(abs(s[:, 0]-s[:, 1]).mean()))
        if full:
            block.update(gain_quantiles=np.quantile(g, [.1, .5, .9, .99], axis=0).tolist(),
                         B_quantiles=np.quantile(s, [.1, .5, .9, .99], axis=0).tolist())
        row[side] = block
    return row


def _cohorts(y, ids, data):
    """Waveform diagnostics at positive endpoints only. Never used for prediction."""
    _, mi, sttc, cd, hyp = y.astype(bool).T
    h = hyp & ~sttc & cd
    out = {}
    for name, mask in (("STTC_MI", sttc & mi), ("HYP_CD_MI_no_STTC", h & mi),
                       ("HYP_CD_no_MI_no_STTC", h & ~mi)):
        keep = mask[ids]
        z = data["stages"][keep, :, -1]
        stable = data["stability"][keep]
        steps = data["steps"][keep, :, 0].sum(0)
        out[name] = dict(n=int(mask.sum()), supported=int(keep.sum()),
                         repeated=np.isfinite(stable).sum(0).tolist(),
                         coherence=np.nanmean(stable, axis=0).tolist(),
                         steps=steps.tolist(), squared_changes=z[:, :, 4:].sum(0).tolist())
    return out


def _report(y, fold, ids, data):
    return dict(split="fit", missing=len(y)-len(ids),
                max_error=dict(zip(ERRORS, data["errors"].max((0, 1)).tolist(), strict=True)),
                layout=dict(arms=list(ARMS), stages=list(STAGES), stage_columns=[*ARMS, *DISTANCES],
                            projection=list(PROJECTION), steps=list(STEPS), repeat=list(REPEAT),
                            ordered=list(ARMS[:3]), flags=["near_cancel", "gain_gt_2", "floor"],
                            allocation=["minus_D", "A", "gain", "median_remainder", "B"],
                            allocation_columns=["squared_norm", "dot_final_change"], quantiles=[.1, .5, .9, .99],
                            sides=list(SIDES), reference=["repolarization", "QRS"]),
                supported=_summary(data, np.ones(len(ids), dtype=bool), True),
                folds=[_summary(data, fold[ids] == i) for i in FOLDS],
                positive_endpoints=_cohorts(y, ids, data))


def _equal(x, y):
    if not np.allclose(x, y, atol=TOL, rtol=2e-13):
        raise ValueError("AH geometry ledger does not reconcile")


def _check_steps(steps):
    if (not np.isfinite(steps).all() or np.min(steps) < -TOL
            or np.any(steps[..., 10] > steps[..., 9]+TOL)):
        raise ValueError("Invalid AH step decomposition")
    for sl in (slice(1, 4), slice(4, 7), slice(7, 9)):
        _equal(steps[..., sl].sum(-1), steps[..., 0])


def _check_row(row, prior):
    if row["n"] != prior["support"] or not 0 <= row["single"] <= row["n"] <= row["beats"]:
        raise ValueError("Changed AH support")
    for side in SIDES:
        block = row[side]
        projection, steps, stages, allocation, center, flags, weight = (
            np.asarray(block[k]) for k in ("projection", "steps", "stages", "allocation", "center",
                                          "flags", "weight"))
        _check_steps(steps)
        _equal(steps[0, [0, 7, 8, 9, 10]], steps[1, [0, 7, 8, 9, 10]])
        _equal(projection[:, :-1].sum(1), projection[:, -1])
        _equal(projection[0, :4], projection[1, :4])
        _equal(projection[0, 4:6], -projection[1, 4:6])
        _equal(projection[:, -1], stages[0, :3])
        _equal(projection[:, 0], stages[0, 3])
        _equal(stages[0, 3], stages[1, 3])
        _equal(stages[0, -2:], projection[0, 1:3])
        _equal(stages[:, 4:6].mean(1), stages[:, -2:].sum(1))
        _equal(stages[:, 7], 4*stages[:, -1])
        _equal(allocation[..., 1].sum(0), stages[3, 4:7])
        if (np.any(center < 0) or np.any(center > stages[2, :4]+TOL) or np.any(stages < 0)
                or np.any(stages[3, :4] > row["n"]/2) or np.any(allocation[..., 0] < 0)
                or np.any(flags < 0) or np.any(flags > row["beats"]) or np.any(weight < 0)
                or np.any(weight > stages[0, 3]+TOL) or flags.dtype.kind not in "iu"
                or np.any(abs(np.asarray(block["coherence"])) > 1+TOL)
                or np.any(np.asarray(block["repeated"]) > row["n"]-row["single"])):
            raise ValueError("Invalid AH energy, consistency or diagnostic count")
        for i, arm in enumerate(ARMS[:3]):
            ref = prior["energy"][arm][side]
            if ref["beats"] != row["beats"] or ref["hits"] != flags[i, 2]:
                raise ValueError("Different AH beat or floor count")
            _equal([stages[0, 3], stages[1, i], weight[i, 2], block["max_gain"][i]],
                   [ref[k] for k in ("target", "actual", "target_hit", "max_gain")])
        if "perturbations" in prior:
            for arm, idx in zip(ARMS[1:], (7, 8, 4), strict=True):
                _equal(np.sqrt(stages[3, idx]/row["n"]),
                       prior["perturbations"][arm][side.lower()+"_rms_distance"])


def check_public(report):
    """No local waveforms required. Check totals against the independent Gen-18 replay."""
    old, cases = _read("lag_verify"), _read("lag_cases")
    total, rows = report["supported"], report["folds"]
    if (report["split"] != "fit" or report["missing"] != old["summary"]["missing"]
            or set(report["max_error"]) != set(ERRORS)
            or not all(0 <= x < TOL for x in report["max_error"].values())
            or any(total[k] != sum(r[k] for r in rows) for k in ("n", "beats", "single"))
            or report["layout"]["arms"] != list(ARMS)
            or report["layout"]["stage_columns"] != [*ARMS, *DISTANCES]):
        raise ValueError("Invalid AH replay or layout")
    _check_row(total, old["summary"])
    for row, prior in zip(rows, old["folds"], strict=True):
        _check_row(row, prior)
    for side in SIDES:
        block = total[side]
        for name in ("steps", "projection", "stages", "allocation", "center", "flags", "weight", "repeated"):
            _equal(np.sum([r[side][name] for r in rows], axis=0), block[name])
        for name, key in (("mean_gain", "beats"), ("mean_B", "n"),
                          ("mean_abs_gain_delta", "beats"), ("mean_abs_B_delta", "n")):
            _equal(np.average([r[side][name] for r in rows], weights=[r[key] for r in rows], axis=0),
                   block[name])
        _equal(np.sum([np.multiply(r[side]["coherence"], r[side]["repeated"]) for r in rows], axis=0),
               np.multiply(block["coherence"], block["repeated"]))
        for field, cap in (("gain_quantiles", block["max_gain"]), ("B_quantiles", np.sqrt(72))):
            q = np.asarray(block[field])
            if not (np.all(np.diff(q, axis=0) >= 0) and np.all((q >= 0) & (q <= np.asarray(cap)+TOL))):
                raise ValueError("Invalid AH gain quantiles")
    for key, ref in (("STTC_MI", cases["groups"]["STTC_MI"]),
                     ("HYP_CD_MI_no_STTC", cases["hyp_no_sttc_by_positive"]["11"]),
                     ("HYP_CD_no_MI_no_STTC", cases["hyp_no_sttc_by_positive"]["01"])):
        g = report["positive_endpoints"][key]
        if g["n"] != sum(v["positive"] for v in ref["folds"]) or not 0 < g["supported"] <= g["n"]:
            raise ValueError("Different AH positive cohort")
        _check_steps(np.asarray(g["steps"]))
        change = np.asarray(g["squared_changes"])
        _equal(change[:, :2].mean(1), change[:, -2:].sum(1))
        _equal(change[:, 3], 4*change[:, -1])


if __name__ == "__main__":
    with threadpool_limits(1):
        labels, assignment = observe.index()
        report = _report(labels, assignment, *_replay(assignment))
    check_public(report)
    publish("ah_geometry", report)
