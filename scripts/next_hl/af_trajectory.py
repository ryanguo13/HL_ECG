"""Post-hoc timing audit of AF, AFqrank and AFrrank on locked grouped-fit strips."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import alignment, alignment_design as design, observe, orientation
from .alignment_cases import CLASSES, _masks
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS


ARMS = ("AF", "AFqrank", "AFrrank")
HEADS = ("AC", "AE", *ARMS)
CONTRASTS = ("AC", "AFqrank", "AFrrank", "AC_AE_Q_agree")
GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_no_STTC")
PHASES = {"Q": 16, "R": 12}
STAGES = ("beat", "median", "B")
TOL = 2e-10


def _coherence(x):
    """Across all beat pairs, sum of twice dot products over sum of both energies."""
    norm = np.sum(x*x)
    if len(x) < 2 or not norm:
        return np.nan
    return (np.sum(x.sum(axis=0)**2) - norm) / ((len(x)-1)*norm)


def _movement(x):
    """Original slot -> length rank. Ties keep their relative order in each beat."""
    beats, n, _ = x.shape
    energy = np.sum(x*x, axis=2)
    order = np.argsort(energy, axis=1, kind="stable")
    rows = np.arange(beats)[:, None]
    ranked = x[rows, order]
    dest = order.argsort(axis=1)
    phase = np.arange(n)
    src = phase // (n//4)
    transition = np.bincount((4*src + dest//(n//4)).ravel(), minlength=16).reshape(4, 4)
    low = energy < .5
    edge = (phase == 0) | (phase == n-1)
    displacement = np.abs(dest-phase)
    norms = np.sqrt(energy)
    # Split movement of the vector occupying the same slot into norm and direction.
    radial = (norms - norms[rows, order])**2
    drift = np.sum((x-ranked)**2, axis=2)
    cells = 2*edge.astype(int) + low
    by_slot = np.stack([np.bincount(cells.ravel(), weights=v.ravel(), minlength=4)
                        for v in (np.ones_like(energy), displacement, energy, drift, radial)])
    turns = []
    for a, e in ((x, energy), (ranked, energy[rows, order])):
        dot = np.sum(a[:, :-1]*a[:, 1:], axis=2)
        lengths = np.sqrt(e[:, :-1]*e[:, 1:])
        nonzero = lengths > 0
        cos = np.divide(dot, lengths, out=np.zeros_like(dot), where=nonzero)
        strong = (e[:, :-1] >= .5) & (e[:, 1:] >= .5)
        turns.append([[m.sum(), (m & (dot < 0)).sum(), cos[m].sum(),
                       (m & (dot < 0)).any(axis=1).sum()] for m in (nonzero, strong)])
    # Mean absolute rank change for one fixed time across unordered pairs of beats.
    if beats > 1:
        weights = 2*np.arange(beats)+1-beats
        jitter = 2*np.sum(weights[:, None]*np.sort(dest, axis=0))/(n*beats*(beats-1))
    else:
        jitter = np.nan
    return order, dict(position=transition, slots=by_slot, turns=np.asarray(turns),
                       moved=(dest != phase).sum(), jitter=jitter,
                       consistency=np.array([_coherence(x), _coherence(ranked)]))


def _stages(z):
    med = np.median(z, axis=0).ravel()
    return z, med, med / np.sqrt(2*(np.dot(med, med)+1/144))


def _measure(u, r, codes):
    """Recompute registered D/W in a second formulation. No additional candidate codes."""
    if (not len(u) or u.shape != (len(u), 16, 12) or r.shape != (len(u), 12, 12)
            or codes.shape != (3, 1248) or not all(np.isfinite(x).all() for x in (u, r, codes))):
        raise ValueError("Invalid AF geometry or cache row")
    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    qo, q = _movement(u)
    ro, rep = _movement(b)
    out = {"beats": len(u), **{"Q_"+k: v for k, v in q.items()}, **{"R_"+k: v for k, v in rep.items()}}
    d = (u @ b.swapaxes(1, 2)) / np.sqrt(192.)
    outer = u[:, :, :, None]*b.mean(axis=1)[:, None, None, :]
    i, j = np.triu_indices(12, 1)
    w = (outer - outer.swapaxes(2, 3))[:, :, i, j]/4.
    code_error = energy_error = shrink_error = 0.
    for name, z, saved in (("D", d, codes[:, :192]), ("W", w, codes[:, 192:])):
        ranked_q = np.take_along_axis(z, qo[:, :, None], axis=1)
        ranked_r = np.take_along_axis(z, ro[:, None, :], axis=2) if name == "D" else z
        base = _stages(z)
        energy = np.sum(z*z, axis=(1, 2))
        for a, (arm, block) in enumerate(zip(ARMS, (z, ranked_q, ranked_r), strict=True)):
            stages = _stages(block) if block is not z else base
            code_error = max(code_error, np.max(abs(stages[-1]-saved[a])))
            energy_error = max(energy_error, np.max(abs(np.sum(block*block, axis=(1, 2))-energy)))
            e = np.array([np.sum(t*t) for t in stages])
            shrink_error = max(shrink_error, abs(e[2]-72*e[1]/(1+144*e[1])))
            delta = np.array([np.sum((s-t)**2) for s, t in zip(stages, base, strict=True)])
            out[arm+"_"+name] = np.stack((e, delta))
    if (not np.array_equal(codes[0, 192:].view(np.uint64), codes[2, 192:].view(np.uint64))
            or not max(code_error, energy_error, shrink_error) < TOL):
        raise ValueError("AF replay or energy identity failed")
    out["error"] = np.array([code_error, energy_error, shrink_error])
    return out


def _shard(job):
    key, ids, expected = job
    path = design.CACHE / (key+".npz")
    if observe.digest(path) != expected:
        raise ValueError("Changed AF shard")
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f["rows"], ids):
            raise ValueError("Changed AF row order")
        codes, valid = f["codes"], f["valid"]
    design._check(codes, valid)
    waves = observe.raw_data()[ids]
    rows = []
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AF"))) as pkg:
        for wave, present, stored in zip(waves, valid, codes, strict=True):
            u, r, _ = pkg.inference._af_beats(wave)
            if bool(len(u)) != present:
                raise ValueError("I support mismatch")
            if present:
                rows.append(_measure(u, r, stored[[design.CODES.index(a) for a in ARMS]]))
    return ids[valid], {k: np.asarray([row[k] for row in rows]) for k in rows[0]} if rows else {}


def _replay(fold):
    # support() verifies the grouped-fit waveform, partition indices and all 70 shard digests.
    valid = design.support(fold)
    lock = json.loads(design.MANIFEST.read_bytes())
    jobs = [(k, ids, lock["hashes"][k]) for k, ids in observe.chunks(fold)]
    data = {}
    with ProcessPoolExecutor(3) as pool:
        for i, (ids, rows) in enumerate(pool.map(_shard, jobs), 1):
            for k, a in rows.items():
                if k not in data:
                    data[k] = np.zeros((len(fold), *a.shape[1:]), dtype=a.dtype)
                data[k][ids] = a
            if i % 10 == 0:
                print("AF trajectory", i, "/", len(jobs), flush=True)
    if not np.array_equal(valid, data["beats"] > 0):
        raise ValueError("Incomplete AF replay")
    return data


def _timing(data, mask, side):
    def get(key):
        return data[side+"_"+key][mask]

    cons = get("consistency")
    repeat = np.isfinite(cons).all(1)
    times = get("jitter")
    turns = get("turns").sum(0)
    return dict(position=get("position").sum(0).tolist(), moved=int(get("moved").sum()),
                slots=get("slots").sum(0).tolist(), turns=turns.tolist(),
                repeat=int(repeat.sum()), lower=int((cons[:, 1] < cons[:, 0]).sum()),
                consistency=cons[repeat].mean(0).tolist() if repeat.any() else None,
                jitter=float(np.nanmean(times)) if np.isfinite(times).any() else None)


def _summary(data, mask):
    count = int(mask.sum())
    if not count:
        return None
    beats = int(data["beats"][mask].sum())
    blocks = {}
    for arm in ARMS:
        for block in ("D", "W"):
            k = arm+"_"+block
            energy, delta = data[k][mask].sum(0)/[beats, count, count]
            blocks[k] = dict(energy=energy.tolist(), rms=np.sqrt(delta).tolist())
    return dict(n=count, beats=beats, blocks=blocks,
                **{s: _timing(data, mask, s) for s in PHASES})


FLAGS = {
    "low": "at least 1/8 phases below half energy",
    "edge": "at least half the first/last vectors at or above half energy",
    "turn": "at least 1/4 of all sorted steps connect two strong vectors with negative dot",
    "jitter": "mean absolute rank change across beats >= 1 slot",
    "unstable": "time consistency < 0.90",
    "drop": "consistency falls by >= 0.25 under sorting",
}


def _strata(data):
    beats = data["beats"]
    out = {}
    for s, n in PHASES.items():
        slots = data[s+"_slots"][:, 0]
        turns = data[s+"_turns"][:, 1, 1, 1]
        native, ranked = data[s+"_consistency"].T
        jitter = data[s+"_jitter"]
        for key, flag in dict(low=8*(slots[:, 1]+slots[:, 3]) >= n*beats,
                              edge=slots[:, 2] >= beats, turn=4*turns >= (n-1)*beats,
                              jitter=jitter >= 1, unstable=native < .9, drop=native-ranked >= .25).items():
            eligible = beats > 0
            if key in ("unstable", "drop"):
                eligible &= np.isfinite(native) & np.isfinite(ranked)
            if key == "jitter":
                eligible &= np.isfinite(jitter)
            out[s+"_"+key] = np.where(eligible, 1+flag.astype(int), 0)
    return out


def _gains(cost):
    """Signed AF gains in half-pairs. The last column restricts each layer separately."""
    ac, ae, af, q, r = cost
    isolated = np.zeros_like(ac)
    for level in (0, 1):
        a = ac > level
        agree = (a == (ae > level)) & (a == (q > level))
        isolated += (a.astype(np.int8) - (af > level))*agree
    return np.stack((ac-af, q-af, r-af, isolated))


def _partition(truth, raw, bins):
    if (truth.dtype != np.bool_ or truth.ndim != 1 or raw.shape != (len(HEADS), len(truth))
            or not np.isfinite(raw).all() or truth.all() or not truth.any()):
        raise ValueError("Invalid AF comparison")
    pos, neg = np.flatnonzero(truth), np.flatnonzero(~truth)
    mass = np.zeros((len(truth), len(CONTRASTS), 2), dtype=np.int64)
    for start, loss in _loss_blocks(truth, raw):
        gain = _gains(loss)
        for j, signed in enumerate((gain, -gain)):
            delta = np.maximum(signed, 0)
            mass[pos[start:start+loss.shape[1]], :, j] = delta.sum(2).T
            mass[neg, :, j] += delta.sum(1).T
    if not np.array_equal(mass[pos].sum(0), mass[neg].sum(0)):
        raise ValueError("Unbalanced AF endpoint gains")
    cells = {}
    for axis, level in bins.items():
        if level.shape != truth.shape or not np.isin(level, (0, 1, 2)).all():
            raise ValueError("Invalid AF stratum")
        rows = np.zeros((2, 3, 1+2*len(CONTRASTS)), dtype=np.int64)
        for side, indices in enumerate((pos, neg)):
            for k in range(3):
                subset = indices[level[indices] == k]
                rows[side, k] = [len(subset), *mass[subset].sum(0).ravel()]
        cells[axis] = rows.tolist()
    return dict(positive=len(pos), negative=len(neg), cells=cells)


def effects(panel, axis, side, level, ref):
    """The opposite endpoint is unrestricted. Contributions have the full fold denominator."""
    j = 1+2*CONTRASTS.index(ref)
    n, fixed, introduced, net, rates, shares = 0, 0., 0., [], [], []
    for row in panel:
        cell = row["cells"][axis][side][level]
        n += cell[0]
        fixed += cell[j]/2
        introduced += cell[j+1]/2
        net.append((cell[j]-cell[j+1])/2)
        pairs = cell[0]*row["positive" if side else "negative"]
        rates.append(net[-1]/pairs if pairs else None)
        shares.append(net[-1]/(row["positive"]*row["negative"]))
    return dict(n=n, fixed=fixed, introduced=introduced, net=net,
                rate=float(np.mean(rates)) if None not in rates else None,
                contribution=float(np.mean(shares)))


def _outcomes(data, y, fold, locks):
    bins = _strata(data)
    panels = {k: [] for k in GROUPS}
    missed = np.zeros(len(fold), dtype=int)
    for i in FOLDS:
        held = fold == i
        labels = y[held].astype(bool)
        raw, prob = _load(HEADS, i, labels.shape, locks)
        masks = _masks(labels)
        for group in GROUPS:
            name, keep = masks[group]
            c = CLASSES.index(name)
            local = {k: v[held][keep] for k, v in bins.items()}
            panels[group].append(_partition(labels[keep, c], raw[:, keep, c], local))
            if group == "HYP_no_STTC":
                ac, af = prob[0, :, c], prob[HEADS.index("AF"), :, c]
                common = keep & labels[:, c] & (ac <= .5) & (af <= .5)
                missed[held] = np.where(common, 1+(ac <= .01).astype(int), 0)
    def cohort(mask):
        supported = mask & (data["beats"] > 0)
        return dict(n=int(mask.sum()), supported=_summary(data, supported))

    return panels, {k: [cohort(missed == j), *(cohort((missed == j) & (fold == i)) for i in FOLDS)]
                    for j, k in enumerate(("above_01", "at_most_01"), 1)}


def audit():
    locks = {**orientation.locked(), **alignment.locked()}
    y, fold = observe.index()
    data = _replay(fold)
    valid = data["beats"] > 0
    outcomes, missed = _outcomes(data, y, fold, locks)
    return dict(split="fit", max_error=dict(zip(("code", "beat_energy", "B_energy"),
                                               data["error"].max(0).tolist(), strict=True)),
                missing=int((~valid).sum()), supported=_summary(data, valid),
                folds=[_summary(data, valid & (fold == i)) for i in FOLDS],
                common_fn=missed, stages=list(STAGES), flags=FLAGS, contrasts=list(CONTRASTS),
                outcomes=outcomes, layout=dict(
                    slots="Rows: count, absolute rank shift, energy, squared change, radial part. "
                          "Columns: interior strong/low, edge strong/low. Original slot.",
                    position="Source time quartile x destination rank quartile.",
                    turns="Time/rank x nonzero/both strong x steps, negative dots, cosine sum, "
                          "beats with negative dot. Strong means squared norm >= 0.5.",
                    cells="Positive/negative endpoint x unavailable/flag false/true x count followed "
                          "by repairs and damage in half-pairs for AF vs each contrast. Last contrast "
                          "is AC only where AE and AFqrank agree with AC at that half-loss level.",
                    common_fn="HYP positives without STTC missed by AC and AF, split at AC probability "
                              "0.01. Total and then folds 0 to 4. Wave summaries exclude missing beats."))


def _check_summary(row):
    n, beats = row["n"], row["beats"]
    if not 0 < n <= beats:
        raise ValueError("Invalid AF beat support")
    for s, width in PHASES.items():
        timing = row[s]
        pos = np.asarray(timing["position"])
        slots = np.asarray(timing["slots"])
        turns = np.asarray(timing["turns"])
        reps = timing["repeat"]
        if (pos.shape != (4, 4) or pos.dtype.kind not in "iu" or np.any(pos < 0)
                or any(np.any(pos.sum(axis) != width*beats//4) for axis in (0, 1))
                or not pos.sum()-pos.trace() <= timing["moved"] <= width*beats
                or slots.shape != (5, 4) or not np.all(np.isfinite(slots)) or np.any(slots < 0)
                or slots[0].sum() != width*beats or slots[0, 2:].sum() != 2*beats
                or np.any(slots[2] > slots[0]+TOL) or np.any(slots[4] > slots[3]+TOL)
                or np.any(slots[2, 1::2] > .5*slots[0, 1::2]+TOL)
                or np.any(slots[2, ::2] < .5*slots[0, ::2]-TOL)
                or turns.shape != (2, 2, 4) or not np.all(np.isfinite(turns))
                or np.any(turns[:, :, 0] > (width-1)*beats)
                or np.any(turns[:, 1, :2] > turns[:, 0, :2])
                or np.any(turns[:, :, 1] > turns[:, :, 0])
                or np.any(abs(turns[:, :, 2]) > turns[:, :, 0]+TOL)
                or np.any(turns[:, :, 3] > np.minimum(turns[:, :, 1], beats))
                or not 0 <= timing["lower"] <= reps <= n
                or (reps and not all(abs(x) <= 1+TOL for x in timing["consistency"]))
                or (timing["jitter"] is not None and not 0 <= timing["jitter"] < width)):
            raise ValueError("Invalid AF movement or consistency")
    blocks = row["blocks"]
    for name, b in blocks.items():
        e, rms = np.asarray(b["energy"]), np.asarray(b["rms"])
        base = np.asarray(blocks["AF_"+name[-1]]["energy"])
        if (e.shape != (3,) or rms.shape != (3,) or not np.all((e >= 0) & (rms >= 0))
                or abs(e[0]-base[0]) >= TOL or e[2] > .5+TOL
                or np.any(rms > np.sqrt(e)+np.sqrt(base)+TOL)
                or (name in ("AF_D", "AF_W", "AFrrank_W") and (np.any(rms) or np.any(e != base)))):
            raise ValueError("AF energy or distance mismatch")


def _check_panel(panel, old, overlap, names):
    axes = {s+"_"+k for s in PHASES for k in FLAGS}
    for row, prior, hist in zip(panel, old["folds"], overlap["rank2"], strict=True):
        p, n = row["positive"], row["negative"]
        if (p != prior["positive"] or n != prior["negative"] or set(row["cells"]) != axes):
            raise ValueError("Changed AF pair population")
        # Independent marginal from the published AE/AF joint half-loss bitmap.
        want = np.zeros((len(CONTRASTS), 2), dtype=np.int64)
        for key, count in hist.items():
            ac, ae, af, q, r = (key[names.index(k)] for k in HEADS)
            for j, ref in enumerate((ac, q, r, ac if ac == ae == q else af)):
                if af != ref:
                    want[j, int(af)] += count
        for values in row["cells"].values():
            x = np.asarray(values)
            if (x.shape != (2, 3, 1+2*len(CONTRASTS)) or x.dtype.kind not in "iu"
                    or np.any(x < 0) or x[:, :, 0].sum(1).tolist() != [p, n]
                    or np.any(x[:, :, -2:] > x[:, :, 1:3])
                    or np.any(x[:, :, 1::2]+x[:, :, 2::2] > 2*x[:, :, :1]*np.array([n, p])[:, None, None])
                    or np.any(x[:, :, 1:].sum(1) != want.ravel())):
                raise ValueError("Different AF half-pair accounting")


def check_public(report):
    if (report["split"] != "fit" or report["stages"] != list(STAGES)
            or report["flags"] != FLAGS or report["contrasts"] != list(CONTRASTS)
            or set(report["outcomes"]) != set(GROUPS)
            or set(report["max_error"]) != {"code", "beat_energy", "B_energy"}
            or not all(0 <= x < TOL for x in report["max_error"].values())):
        raise ValueError("Changed AF audit layout or replay")
    total, folds = report["supported"], report["folds"]
    previous = _read("alignment_verify")
    if (report["missing"] != previous["summary"]["missing"]
            or total["beats"] != _read("ae_phase")["supported"]["beats"]
            or any(sum(r[k] for r in folds) != total[k] for k in ("n", "beats"))):
        raise ValueError("Different AF support or beat count")
    _check_summary(total)
    for s in PHASES:
        for key in ("position", "slots", "turns", "moved", "lower", "repeat"):
            if not np.allclose(np.sum([r[s][key] for r in folds], axis=0), total[s][key], rtol=1e-11):
                raise ValueError("AF trajectory fold totals differ")
    for i, row, old in zip(FOLDS, folds, previous["folds"], strict=True):
        _check_summary(row)
        if old["outer"] != i or row["n"] != old["support"]:
            raise ValueError("AF fold changed")
        for arm in ARMS[1:]:
            for name, key in (("D", "dot_rms_distance"), ("W", "wedge_rms_distance")):
                expected = old["perturbations"][arm][key]
                if not abs(row["blocks"][arm+"_"+name]["rms"][2]-expected) < TOL:
                    raise ValueError("AF perturbation differs from historical replay")
    for name, block in total["blocks"].items():
        weights = np.array([[r["beats"], r["n"], r["n"]] for r in folds])
        for key, power in (("energy", 1), ("rms", 2)):
            x = np.array([r["blocks"][name][key] for r in folds])
            m = (weights*x**power).sum(0)/weights.sum(0)
            if not np.allclose(m, np.asarray(block[key])**power, atol=TOL, rtol=0):
                raise ValueError("AF energy fold totals differ")
    old, overlap = _read("alignment_cases"), _read("alignment_overlap")
    for g, panel in report["outcomes"].items():
        _check_panel(panel, old["groups"][g], overlap["groups"][g], overlap["arms"])
    missed = report["common_fn"]
    for tag in ("at_most_01", "above_01"):
        a, *rows = missed[tag]
        if len(rows) != len(FOLDS) or a["n"] != sum(x["n"] for x in rows):
            raise ValueError("AF common misses do not add up")
        for x in missed[tag]:
            if x["supported"]:
                _check_summary(x["supported"])
                if x["supported"]["n"] > x["n"]:
                    raise ValueError("Invalid AF common miss support")
    ac, af = (old["models"].index(k) for k in ("AC", "AF"))
    for i, part in enumerate(old["groups"]["HYP_no_STTC"]["patterns"], 1):
        count = sum(n for bits, n in part["fn"].items() if bits[ac] == bits[af] == "1")
        if sum(group[i]["n"] for group in missed.values()) != count:
            raise ValueError("Different AF common misses")


if __name__ == "__main__":
    with threadpool_limits(1):
        result = audit()
    check_public(result)
    publish("af_trajectory", result)
