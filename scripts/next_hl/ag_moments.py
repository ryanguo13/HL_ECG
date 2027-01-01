"""Descriptive grouped-fit audit of the registered AG projections, without fitting."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import observe, transfer, transfer_design as design
from .af_trajectory import _coherence
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .transfer_cases import CLASSES, _masks


PARTS = ("mean", "scatter", "residual", "pivot_mean")
ARMS = ("AG", "AGiso", "AGrank")
BLOCKS = ("Q", "R")
STABILITY = ("M", "mean_M", "scatter_M", "mean_projection", "scatter_projection", *ARMS)
ORDER = ("adjacent", "reverse_second", "shift_edges", "stride5", "rank", "strong")
CACHE = PRIVATE / "ag_moments.npz"
TOL = 2e-10
ERRORS = ("moment", "projection", "allocation", "code", "iso_energy", "rank_energy", "scaled_energy")
REFERENCES = ("AC", "AGiso", "AGrank")
GROUPS = ("STTC_MI", "HYP_no_STTC")
FLAGS = ("above_far", "weak", "mean_majority", "concentrated")


def _energy(x):
    return np.sum(x*x, axis=(-2, -1))


def _allocation(total, mean, scatter):
    """Allocate the non-additive coordinate median with the full block's common scale."""
    pooled, m, s = np.median(np.stack((total, mean, scatter)), axis=1)
    scale = np.sqrt(2*(_energy(pooled)+1/144))
    rest = pooled-m-s
    # Sensitivity: select the same one/two beats as the total's median in each coordinate.
    mid = len(total)//2
    idx = np.argsort(total, axis=0, kind="stable")[(len(total)-1)//2:mid+1]
    pivot = np.take_along_axis(mean, idx, axis=0).mean(axis=0)
    pieces = np.stack((m+rest/2, s+rest/2, rest, pivot)) / scale
    return pooled, pieces.reshape(len(PARTS), -1)


def _turns(x):
    """Compare turns across beats by 2x2 Gram minors. No lead-pair or lag codes."""
    beats, n, _ = x.shape
    if beats < 2:
        return np.full(len(ORDER), np.nan)
    a, b = np.triu_indices(beats, 1)
    gram = x[a] @ x[b].swapaxes(1, 2)
    norm2 = np.sum(x*x, axis=2)
    phase = np.arange(n)

    def edges(order, strong=False):
        start, end = order[..., :-1], order[..., 1:]
        rows = np.arange(beats)[:, None]
        dots = np.sum(x[rows, start]*x[rows, end], axis=2)
        left, right = norm2[rows, start], norm2[rows, end]
        area2 = np.maximum(left*right-dots**2, 0.)
        if strong:
            area2 *= (left >= .5) & (right >= .5)
        return np.broadcast_to(start, area2.shape), np.broadcast_to(end, area2.shape), area2

    def compare(first, second):
        p, q, e = first
        r, s, f = second
        row = np.arange(len(a))[:, None]
        dot = (gram[row, p[a], r[b]] * gram[row, q[a], s[b]]
               - gram[row, p[a], s[b]] * gram[row, q[a], r[b]])
        # Exclude unsupported and numerically collinear edges from both sides.
        keep = (e[a] > 1e-14) & (f[b] > 1e-14)
        denom = np.sum((e[a]+f[b])[keep])
        return 2*dot[keep].sum()/denom if denom else np.nan

    t = edges(phase)
    reverse = edges(phase[::-1])
    shift = tuple(np.roll(v, (n-1)//2, axis=1) for v in t)
    far = edges(phase*5 % n)
    rank = edges(np.argsort(norm2, axis=1, kind="stable"))
    strong = edges(phase, strong=True)
    return np.array([compare(t, t), compare(t, reverse), compare(t, shift),
                     compare(far, far), compare(rank, rank), compare(strong, strong)])


def _block(x, ref, stored):
    """x is the measured segment. All moments, traces and turn statistics refer to ref."""
    n, p = x.shape[1], ref.shape[1]
    dx = x-x[:, :1]
    c = (dx-dx.mean(axis=1, keepdims=True))/np.sqrt(n)
    mu = ref.mean(axis=1, keepdims=True)
    centered = ref-mu
    m = ref.swapaxes(1, 2) @ ref / p
    mm = mu.swapaxes(1, 2) @ mu
    ms = centered.swapaxes(1, 2) @ centered / p
    # Independent formulation of the registered projection, via temporal inner products.
    z = (c @ ref.swapaxes(1, 2)) @ ref / p
    zm, zs = c @ mm, c @ ms
    pooled, parts = _allocation(z, zm, zs)
    e, ce = _energy(z), _energy(c)
    iso = c * np.sqrt(np.divide(e, ce, out=np.zeros_like(e), where=ce > 0))[:, None, None]
    order = np.argsort(np.sum(x*x, axis=2), axis=1, kind="stable")
    ranked = np.take_along_axis(z, order[:, :, None], axis=1)
    med = np.stack([pooled, np.median(iso, axis=0), np.median(ranked, axis=0)])
    med_e = _energy(med)
    code = med.reshape(3, -1)/np.sqrt(2*(med_e[:, None]+1/144))
    final_e = (code*code).sum(axis=1)
    errors = np.array([np.max(abs(m-mm-ms)), np.max(abs(z-zm-zs)),
                       np.max(abs(parts[0]+parts[1]-code[0])), np.max(abs(code-stored)),
                       np.max(abs(_energy(iso)-e)), np.max(abs(_energy(ranked)-e)),
                       np.max(abs(final_e-med_e/(2*med_e+1/72)))])
    if not np.all(errors < TOL):
        raise ValueError(f"AG projection, allocation or replay drift: {errors}")
    tr = np.trace(m, axis1=1, axis2=2)
    eig = np.linalg.eigvalsh(m)
    share = np.divide(eig[:, -1], tr, out=np.zeros_like(tr), where=tr > 0)
    mean_tr = np.trace(mm, axis1=1, axis2=2)
    low = tr < .5
    spectrum = np.stack((tr, mean_tr, share, low, e, _energy(zm), _energy(zs),
                         2*np.sum(zm*zs, axis=(1, 2)), e*low, tr > 0, tr*low)).sum(1)
    stability = np.array([_coherence(v) for v in (m, mm, ms, zm, zs, z, iso, ranked)])
    energy = np.stack((np.array([_energy(v).sum() for v in (z, iso, ranked)]), med_e, final_e))
    return parts, dict(errors=errors, spectrum=spectrum, stability=stability, turns=_turns(ref),
                       energy=energy, distance=((code-code[0])**2).sum(1))


def _measure(u, r, stored):
    if (not len(u) or u.shape != (len(u), 16, 12) or r.shape != (len(u), 12, 12)
            or stored.shape != (3, 336) or not all(np.isfinite(v).all() for v in (u, r, stored))):
        raise ValueError("Invalid grouped AG trajectories or observations")
    b = r/np.sqrt(1+np.sum(r*r, axis=2, keepdims=True))
    q, qr = _block(u, b, stored[:, :192])
    rep, rr = _block(b, u, stored[:, 192:])
    return dict(beats=len(u), **dict(zip(PARTS, np.hstack((q, rep)), strict=True)),
                **{k: np.stack((qr[k], rr[k])) for k in qr})


def _shard(job):
    key, ids, expected = job
    path = design.CACHE / (key+".npz")
    if observe.digest(path) != expected:
        raise ValueError("Changed AG shard")
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f["rows"], ids):
            raise ValueError("Changed AG row order")
        codes, valid = f["codes"], f["valid"]
    design._check(codes, valid)
    waves = observe.raw_data()[ids]
    rows = []
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AG"))) as pkg:
        for wave, present, stored in zip(waves, valid, codes, strict=True):
            u, r, _ = pkg.inference._ag_beats(wave)
            if bool(len(u)) != present:
                raise ValueError("I support mismatch")
            if present:
                rows.append(_measure(u, r, stored[[design.CODES.index(a) for a in ARMS]]))
    return ids[valid], {k: np.asarray([row[k] for row in rows]) for k in rows[0]} if rows else {}


def _fingerprint(data):
    h = sha256()
    for name in PARTS:
        h.update(np.ascontiguousarray(data[name]).view(np.uint8))
    return h.hexdigest()


def _replay(fold):
    valid = design.support(fold)  # Verifies grouped-fit waveforms, split, source and shard digests.
    manifest = observe.digest(design.MANIFEST)
    lock = json.loads(design.MANIFEST.read_bytes())
    jobs = [(k, ids, lock["hashes"][k]) for k, ids in observe.chunks(fold)]
    data = {}
    with ProcessPoolExecutor(4) as pool:
        for i, (ids, rows) in enumerate(pool.map(_shard, jobs), 1):
            for k, a in rows.items():
                if k not in data:
                    data[k] = np.zeros((len(fold), *a.shape[1:]), dtype=a.dtype)
                data[k][ids] = a
            if i % 10 == 0:
                print("AG moments", i, "/", len(jobs), flush=True)
    if not np.array_equal(valid, data["beats"] > 0) or observe.digest(design.MANIFEST) != manifest:
        raise ValueError("Incomplete or changed AG replay")
    observe.save(CACHE, fold=fold, manifest=manifest, fingerprint=_fingerprint(data), **data)
    return data


def load_parts(fold):
    """Read only this audit's allocations. All columns use the full AG median's scale."""
    with np.load(CACHE, allow_pickle=False) as f:
        if (not np.array_equal(fold, observe.index()[1]) or not np.array_equal(f["fold"], fold)
                or f["manifest"].item() != observe.digest(design.MANIFEST)):
            raise ValueError("AG allocation split or manifest changed")
        data = {k: f[k] for k in PARTS}
        valid = f["beats"] > 0
        if (any(v.shape != (len(fold), 336) or v.dtype != np.float64 or not np.isfinite(v).all()
                or v[~valid].any() for v in data.values()) or f["fingerprint"].item() != _fingerprint(data)):
            raise ValueError("AG allocation layout or digest changed")
    return data


def _distribution(v):
    valid = v[np.isfinite(v)]
    if not len(valid):
        return dict(n=0, mean=None, quantiles=None)
    return dict(n=len(valid), mean=float(valid.mean()), quantiles=np.quantile(valid, [.1, .5, .9]).tolist())


def _summary(data, mask):
    n, beats = int(mask.sum()), int(data["beats"][mask].sum())
    row = dict(n=n, beats=beats)
    for j, block in enumerate(BLOCKS):
        def get(k):
            return data[k][mask, j]

        tr, mt, leading, low, e, em, es, cross, elow, nonzero, tlow = get("spectrum").sum(0)
        energy = get("energy").sum(0)/np.array([[beats], [n], [n]])
        sl = slice(0, 192) if not j else slice(192, None)
        mean, scatter, rest, pivot = (data[k][mask, sl] for k in PARTS)
        base = mean+scatter
        allocations = np.stack([np.sum(v*v, axis=1) for v in
                                (base, mean, scatter, rest, mean-pivot, mean-rest/2, scatter-rest/2)], axis=1)
        turns = get("turns")
        common = np.isfinite(turns).all(axis=1)
        row[block] = dict(
            beat=dict(trace=float(tr/beats), mean_trace_share=float(mt/tr), nonzero=int(nonzero),
                      top_share=float(leading/nonzero), low=int(low), low_trace_share=float(tlow/tr),
                      low_energy_share=float(elow/e), mean_share=float(em/e), scatter_share=float(es/e),
                      interaction_share=float(cross/e)),
            stability={k: _distribution(v) for k, v in zip(STABILITY, get("stability").T, strict=True)},
            turns={k: _distribution(v) for k, v in zip(ORDER, turns.T, strict=True)},
            matched=dict(n=int(common.sum()), means=turns[common].mean(0).tolist(),
                         greater=(turns[common, :1] > turns[common]).sum(0).tolist()),
            energy=energy.tolist(), rms_distance=np.sqrt(get("distance").mean(0)).tolist(),
            rms_allocation=np.sqrt(allocations.mean(0)).tolist(),
            residual_changed=int((allocations[:, 3] > TOL**2).sum()),
            below_floor=(get("energy")[:, 1] < 1/144).sum(0).tolist())
    return row


def _flags(data):
    """Descriptive bins only, with an explicit missing level for each diagnostic."""
    valid = data["beats"] > 0
    out = {}
    for j, name in enumerate(BLOCKS):
        spectrum = data["spectrum"][:, j].T
        tr, mean_tr, top, nonzero = spectrum[[0, 1, 2, 9]]
        adjacent, far = data["turns"][:, j, [0, 3]].T
        for k, flag, ok in (
            ("above_far", adjacent > far, np.isfinite(adjacent+far)),
            ("weak", data["energy"][:, j, 1, 0] < 1/144, valid),
            ("mean_majority", 2*mean_tr >= tr, tr > 0),
            ("concentrated", 4*top >= 3*nonzero, nonzero > 0),
        ):
            out[name+"_"+k] = np.where(valid & ok, 1+flag.astype(int), 0)
    return out


def _partition(truth, scores, flags):
    """Each pair appears once per diagnostic, classified only by its positive endpoint."""
    if (truth.dtype != np.bool_ or truth.ndim != 1 or scores.shape != (1+len(REFERENCES), len(truth))
            or not np.isfinite(scores).all() or not truth.any() or truth.all()):
        raise ValueError("Invalid AG endpoint comparison")
    p = int(truth.sum())
    changes = np.zeros((p, len(REFERENCES), 2), dtype=np.int64)
    for start, losses in _loss_blocks(truth, scores):
        gains = losses[1:]-losses[:1]
        counts = np.stack((np.maximum(gains, 0).sum(2), np.maximum(-gains, 0).sum(2)), axis=2)
        changes[start:start+losses.shape[1]] = counts.swapaxes(0, 1)
    cells = {}
    for name, levels in flags.items():
        if levels.shape != truth.shape or not np.isin(levels, (0, 1, 2)).all():
            raise ValueError("Invalid AG diagnostic levels")
        groups = levels[truth]
        cells[name] = [[int((groups == i).sum()), *changes[groups == i].sum(0).ravel().tolist()]
                       for i in range(3)]
    return dict(positive=p, negative=len(truth)-p, cells=cells)


def _outcomes(data, y, fold):
    locks = transfer.locked()
    flags = _flags(data)
    panels = {k: [] for k in GROUPS}
    for i in FOLDS:
        held = fold == i
        labels = y[held].astype(bool)
        raw, _ = _load(("AG", *REFERENCES), i, labels.shape, locks)
        for key in GROUPS:
            target, keep = _masks(labels)[key]
            c = CLASSES.index(target)
            local = {k: v[held][keep] for k, v in flags.items()}
            panels[key].append(_partition(labels[keep, c], raw[:, keep, c], local))
    return panels


def effects(rows, axis, level, ref):
    """Aggregate counts and within-bin reversal rate changes with equal outer-fold weights."""
    j = 1+2*REFERENCES.index(ref)
    cells = np.array([r["cells"][axis][level] for r in rows])
    pairs = cells[:, 0]*[r["negative"] for r in rows]
    delta = (cells[:, j]-cells[:, j+1])/2
    return dict(n=int(cells[:, 0].sum()), fixed=float(cells[:, j].sum()/2),
                introduced=float(cells[:, j+1].sum()/2), net=delta.tolist(),
                rate=float(np.mean(delta/pairs)) if pairs.all() else None)


def _report(data, y, fold):
    valid = data["beats"] > 0
    _, mi, sttc, cd, hyp = y.T.astype(bool)
    cohort = hyp & ~sttc & cd
    strata = {}
    for key, flag in (("with_MI", mi), ("without_MI", ~mi)):
        keep = cohort & flag
        rows = []
        for mask in (keep, *(keep & (fold == i) for i in FOLDS)):
            x = data["turns"][valid & mask]
            x = x[np.isfinite(x).all((1, 2))]
            rows.append(dict(n=int(mask.sum()), repeat=len(x), means=x.mean(0).tolist()))
        strata[key] = rows
    return dict(split="fit", missing=int((~valid).sum()), one_beat=int((data["beats"] == 1).sum()),
                max_error=dict(zip(ERRORS, data["errors"].max((0, 1)).tolist(), strict=True)),
                supported=_summary(data, valid),
                folds=[_summary(data, valid & (fold == i)) for i in FOLDS],
                outcomes=_outcomes(data, y, fold), hyp_cd_no_sttc=strata,
                layout=dict(arms=list(ARMS), stages=["beat", "median", "scaled"],
                            rms_allocation=["AG", *PARTS[:3], "mean_minus_pivot", "solo_mean", "solo_scatter"],
                            quantiles=[.1, .5, .9], turns=list(ORDER), references=list(REFERENCES),
                            cells="Positive endpoint only. Missing, false, true. Count then repairs and "
                                  "damage in half-pairs from each reference to AG.",
                            reference="Q uses B (repolarization), R uses U (QRS)."))


def _check_row(row):
    n, beats = row["n"], row["beats"]
    if not 0 < n <= beats:
        raise ValueError("Changed AG beat count")
    for k in BLOCKS:
        d = row[k]
        e, rms, alloc = (np.asarray(d[name]) for name in ("energy", "rms_distance", "rms_allocation"))
        if (e.shape != (3, 3) or rms.shape != (3,) or alloc.shape != (7,)
                or not np.all((e >= 0) & (e <= 1+TOL)) or np.any(e[-1] > .5+TOL)
                or np.ptp(e[0]) >= TOL or abs(alloc[0]**2-e[2, 0]) >= TOL
                or not np.all(alloc >= 0) or rms[0] != 0 or not np.all(rms >= 0)
                or np.any(rms > np.sqrt(e[2])+np.sqrt(e[2, 0])+TOL)
                or not 0 <= d["residual_changed"] <= n
                or len(d["below_floor"]) != len(ARMS) or any(not 0 <= v <= n for v in d["below_floor"])):
            raise ValueError("Invalid AG allocation or energy")
        b = d["beat"]
        if (not 0 <= b["low"] <= beats or not 0 < b["nonzero"] <= beats
                or not all(0 <= b[a] <= 1+TOL for a in ("trace", "mean_trace_share", "top_share",
                                                         "low_trace_share", "low_energy_share"))
                or abs(b["mean_share"]+b["scatter_share"]+b["interaction_share"]-1) >= TOL
                or min(b["mean_share"], b["scatter_share"]) < 0):
            raise ValueError("Inconsistent AG moment spectrum or decomposition")
        for key, fields in (("turns", ORDER), ("stability", STABILITY)):
            if set(d[key]) != set(fields):
                raise ValueError("Changed AG repeatability layout")
            for result in d[key].values():
                q = np.asarray(result["quantiles"])
                if (not 0 < result["n"] <= n or abs(result["mean"]) > 1+TOL or q.shape != (3,)
                        or not np.all(abs(q) <= 1+TOL) or np.any(np.diff(q) < 0)):
                    raise ValueError("Invalid AG consistency")
        matched = d["matched"]
        if (not 0 < matched["n"] <= n or len(matched["greater"]) != len(ORDER)
                or len(matched["means"]) != len(ORDER) or matched["greater"][0]
                or not all(0 <= x <= matched["n"] for x in matched["greater"])
                or not all(abs(x) <= 1+TOL for x in matched["means"])):
            raise ValueError("Invalid AG matched comparisons")


def _check_panel(panel, prior, names):
    expected = {side+"_"+key for side in BLOCKS for key in FLAGS}
    for row, old in zip(panel, prior, strict=True):
        p, n = row["positive"], row["negative"]
        if p != old["positive"] or n != old["negative"] or set(row["cells"]) != expected:
            raise ValueError("AG endpoint population or flags changed")
        wanted = np.zeros((len(REFERENCES), 2), dtype=np.int64)
        for bits, count in old["rank2"].items():
            ag = int(bits[names.index("AG")])
            for i, ref in enumerate(REFERENCES):
                if int(bits[names.index(ref)]) != ag:
                    wanted[i, ag] += count
        for cells in row["cells"].values():
            v = np.asarray(cells)
            if (v.shape != (3, 1+2*len(REFERENCES)) or v.dtype.kind not in "iu" or np.any(v < 0)
                    or v[:, 0].sum() != p or np.any(v[:, 1::2]+v[:, 2::2] > 2*n*v[:, :1])
                    or not np.array_equal(v[:, 1:].sum(0), wanted.ravel())):
                raise ValueError("AG endpoint totals do not reproduce the published bitmaps")


def check_public(report):
    old = _read("transfer_verify")
    total, rows = report["supported"], report["folds"]
    if (report["split"] != "fit" or set(report["max_error"]) != set(ERRORS)
            or not all(0 <= v < TOL for v in report["max_error"].values())
            or report["missing"] != old["summary"]["missing"] or total["n"] != old["summary"]["support"]
            or total["beats"] != _read("af_trajectory")["supported"]["beats"]
            or set(report["outcomes"]) != set(GROUPS)
            or report["layout"]["arms"] != list(ARMS) or report["layout"]["references"] != list(REFERENCES)
            or any(sum(r[k] for r in rows) != total[k] for k in ("n", "beats"))):
        raise ValueError("Different AG replay, support or layout")
    _check_row(total)
    for row, before in zip(rows, old["folds"], strict=True):
        _check_row(row)
        if row["n"] != before["support"]:
            raise ValueError("AG fold support changed")
        for k in BLOCKS:
            for j, ref in enumerate(ARMS[1:], 1):
                dist = before["perturbations"][ref][k.lower()+"_rms_distance"]
                if abs(dist-row[k]["rms_distance"][j]) >= TOL:
                    raise ValueError("AG perturbation differs from the prior replay")
    for k in BLOCKS:
        if total[k]["matched"]["n"] != total["n"]-report["one_beat"]:
            raise ValueError("Changed matched support")
        for name in ("n", "greater"):
            if not np.array_equal(np.sum([r[k]["matched"][name] for r in rows], axis=0), total[k]["matched"][name]):
                raise ValueError("AG consistency totals do not reconcile")
        for name, power in (("energy", 1), ("rms_allocation", 2), ("rms_distance", 2)):
            vals = np.asarray([r[k][name] for r in rows])**power
            weights = np.asarray([r["n"] for r in rows])[:, None]
            if name == "energy":
                weights = np.array([[r["beats"], r["n"], r["n"]] for r in rows])[:, :, None]
            avg = (vals*weights).sum(0)/weights.sum(0)
            if not np.allclose(avg, np.asarray(total[k][name])**power, rtol=0, atol=TOL):
                raise ValueError("AG fold energies do not reconcile")
    prior = _read("transfer_cases")
    for group, panel in report["outcomes"].items():
        _check_panel(panel, prior["groups"][group]["patterns"], prior["models"])
    for total_group, *groups in report["hyp_cd_no_sttc"].values():
        values = np.array([g["means"] for g in groups])
        if (values.shape != (len(FOLDS), 2, len(ORDER)) or not np.all(abs(values) <= 1+TOL)
                or not all(0 < g["repeat"] <= g["n"] for g in groups)
                or any(total_group[k] != sum(g[k] for g in groups) for k in ("n", "repeat"))
                or not np.allclose(total_group["means"], np.average(values, axis=0,
                                   weights=[g["repeat"] for g in groups]), rtol=0, atol=TOL)):
            raise ValueError("Inconsistent HYP and CD repeatability")


if __name__ == "__main__":
    with threadpool_limits(1):
        y, fold = observe.index()
        report = _report(_replay(fold), y, fold)
    check_public(report)
    publish("ag_moments", report)
