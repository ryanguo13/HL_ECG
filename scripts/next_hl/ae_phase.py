"""Post-hoc AE phase and peak audit. Only existing grouped-fit waveforms and heads."""

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth
from . import observe, orientation, orientation_design
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS


ARMS = ("AE", "AEsort", "AEpool")
HEADS = ("AC", *ARMS, "AEsym", "AEskew")
REFS = tuple(k for k in HEADS if k != "AE")
GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_no_STTC")
LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
TOL = 2e-10
LEADS = np.arange(12)
UPPER = np.triu_indices(12, 1)
OFF = ~np.eye(12, dtype=bool)


def _sample(wave):
    """Use A's detector and bounds, reconstruct I's windows, first absolute peaks and phases."""
    x = np.asarray(wave, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    if not len(centers):
        return None
    trace = _a_smooth(np.where(ok[:, None], x, 0.), 3, axis=1)
    beats = trace.T[centers[:, None] + np.arange(-80, 81)].transpose(0, 2, 1).copy()
    baseline = beats[:, :, 25:41].mean(2)
    beats -= baseline[:, :, None]
    on, off = _a_bounds(beats, ok).T
    rr = np.diff(centers)
    next_rr = np.r_[rr, np.median(rr) if rr.size else 500.]
    origin = centers - 80 + off
    start = origin + 10
    stop = np.minimum(origin + np.minimum(200, (11*next_rr//20).astype(int)),
                      np.r_[centers[1:]-60, 5000])
    keep = (on >= 0) & (stop < 5000) & (stop-start >= 30)
    if not keep.any():
        return None
    start, stop, on, off, beats = (t[keep] for t in (start, stop, on, off, beats))
    tick = np.arange(161)
    mask = (tick >= on[:, None]) & (tick < off[:, None])
    peak = np.where(mask[:, None], abs(beats), -1.).argmax(2)
    value = beats[np.arange(len(peak))[:, None], LEADS, peak]
    edge = np.minimum(peak-on[:, None], off[:, None]-1-peak)
    pos = (stop-start)[:, None] * LEADS / 11
    t = pos.astype(int)
    u = start[:, None] + t
    v = trace.T[u] + (pos-t)[:, :, None] * (trace.T[np.minimum(u+1, stop[:, None])] - trace.T[u])
    return value, np.tanh((v-baseline[keep, None])/.1), peak, edge, ok


def _spread(peak, mask):
    """Per-beat maximum delay in ms, then record median. Exclude beats with <2 eligible leads."""
    span = np.where(mask, peak, -1).max(1) - np.where(mask, peak, 161).min(1)
    valid = mask.sum(1) >= 2
    return float(np.median(2*span[valid])) if valid.any() else -1.


def _peaks(value, peak, edge, ok):
    # A's active threshold and I's QRS tanh scale. Near edge means 0, 2 or 4 ms.
    active = (abs(value) >= .025) & ok
    core = (abs(value) >= .3) & ok
    near = edge < 3
    valid = core & ~near
    valid &= (valid.sum(1) >= 2)[:, None]
    # Retain sums by lead, never positions, times or individual waveforms in the release.
    ordered = np.sort(np.where(valid, peak, 161), axis=1)
    m = valid.sum(1)
    ix = np.arange(len(peak))
    center_ms = ordered[ix, (m-1)//2] + ordered[ix, m//2]
    offset_ms = 2*peak - center_ms[:, None]
    by_lead = np.stack((ok*len(value), (active & near).sum(0), (active & ~core).sum(0),
                        (~active & ok).sum(0), valid.sum(0), (offset_ms*valid).sum(0),
                        (abs(offset_ms)*valid).sum(0), ((abs(offset_ms) > 20) & valid).sum(0)))
    return dict(beats=len(value), accepted=int(ok.sum())*len(value), by_lead=by_lead,
                weak=int(((~active) & ok).sum()), subscale=int((active & ~core).sum()),
                first_or_last=int((active & (edge == 0)).sum()), edge=int((active & near).sum()),
                core_edge=int((core & near).sum()), core=int(core.sum()),
                spread=_spread(peak, active), interior=_spread(peak, active & ~near),
                strong=_spread(peak, core & ~near))


def _blocks(a, b):
    """Full outer products. Cross-check S and A separately using squared inner products."""
    matrix = a[:, None, :, None]*b[:, :, None, :]
    i, j = UPPER
    x, y = matrix[:, :, i, j], matrix[:, :, j, i]
    blocks = np.stack((x+y, x-y), axis=1) / np.sqrt(24.)
    aa = np.sum(a*a, axis=1)[:, None]
    bb = np.sum(b*b, axis=2)
    dot2 = np.sum(a[:, None]*b, axis=2)**2
    diag = np.sum((a[:, None]*b)**2, axis=2)
    want = np.stack((aa*bb+dot2-2*diag, aa*bb-dot2), axis=1) / 24.
    energy = np.sum(blocks**2, axis=-1)
    direct = np.sum(matrix[:, :, OFF]**2, axis=-1) / 12.
    err = max(np.max(abs(energy-want)), np.max(abs(energy.sum(1)-direct)))
    return blocks, energy, err


def _measure(sample, codes):
    value, r, peak, edge, ok = sample
    out = _peaks(value, peak, edge, ok)
    q = np.tanh(value/.3)
    qq, rr = np.sum(q*q, axis=1), np.sum(r*r, axis=2)
    scale2 = (1+qq[:, None])*(1+rr)
    a, b = q / np.sqrt(1+qq[:, None]), r / np.sqrt(1+rr[:, :, None])
    ranked = np.take_along_axis(b, b.argsort(axis=1), axis=1)
    if not np.array_equal(b, np.take_along_axis(ranked, b.argsort(axis=1).argsort(axis=1), axis=1)):
        raise ValueError("Changed AE lead marginals")
    b2, ranked2 = (np.sum(x*x, axis=2) for x in (b, ranked))
    out.update(over_one=int((ranked2 > 1).sum()), max_b2=float(ranked2.max()),
               b2_shift=float(abs(ranked2-b2).sum()/2), b2=float(b2.sum()))
    errors = dict(identity=0., energy=0., shrink=0., code=0.)
    for arm, left, right in (("AE", a, b), ("AEsort", a, ranked),
                             ("AEpool", np.median(a, axis=0)[None], np.median(b, axis=0)[None])):
        z, energy, err = _blocks(left, right)
        errors["identity"] = max(errors["identity"], err)
        final = np.median(z, axis=0)
        if codes[arm].shape != (1584,):
            raise ValueError("Invalid AE width")
        errors["code"] = max(errors["code"], np.max(abs(final.ravel()-codes[arm])))
        if arm == "AE":
            natural, med, base = z, final, energy
            raw = (qq[:, None]*rr - np.sum((q[:, None]*r)**2, axis=2))/12
            errors["shrink"] = np.max(abs(raw/scale2 - energy.sum(1)))
            out["pre_h"] = float(raw.sum())
        elif arm == "AEsort":
            errors["energy"] = np.max(abs(base.sum((1, 2))-energy.sum((1, 2))))
            out["phase_shift"] = float(abs(energy.sum(1)-base.sum(1)).sum()/2)
            out["moved_to_A"] = float((energy[:, 1]-base[:, 1]).sum())
        # For AEpool the one pooled vector is broadcast against every beat in this record.
        for k, block in enumerate(("S", "A")):
            key = f"{arm}_{block}_"
            out[key+"beats"] = float(energy[:, k].sum() * (len(value) if arm == "AEpool" else 1))
            out[key+"record"] = float(np.sum(final[k]**2))
            if arm != "AE":
                out[key+"beat_delta"] = float(np.sum((z[:, k]-natural[:, k])**2))
                out[key+"delta"] = float(np.sum((final[k]-med[k])**2))
                out[key+"dot"] = float(np.sum(final[k]*med[k]))
    if not all(0 <= e < TOL for e in errors.values()):
        raise ValueError(f"AE phase audit failed {errors}")
    return out, errors


def _replay(fold):
    # All three observations are strip-local. _read verifies the fit waveform and shard digests.
    support, codes = orientation_design._read(fold, codes=True)
    waves = observe.raw_data()
    rows = []
    maxima = {}
    for i, wave in enumerate(waves):
        sample = _sample(wave)
        if (sample is not None) != support[i]:
            raise ValueError("Different I support")
        if sample is None:
            rows.append(None)
            continue
        row, errors = _measure(sample, {k: codes[k][i] for k in ARMS})
        rows.append(row)
        for k, v in errors.items():
            maxima[k] = max(maxima.get(k, 0.), float(v))
        if i % 3000 == 0:
            print("AE phase replay", i, maxima, flush=True)
    fields = next(r for r in rows if r)
    return {k: np.array([r[k] if r else np.zeros_like(fields[k]) for r in rows]) for k in fields}, maxima


def _summary(d, mask):
    if not np.any(mask):
        return None

    def total(key):
        return float(d[key][mask].sum())

    def quantiles(key):
        x = d[key][mask]
        x = x[x >= 0]
        return dict(n=len(x), ms=np.quantile(x, [.05, .5, .95]).tolist() if len(x) else None)

    n, beats = int(mask.sum()), int(total("beats"))
    if not beats:
        return dict(n=n, beats=0)
    energy = total("AE_S_beats")+total("AE_A_beats")
    blocks = {}
    for arm in ARMS:
        for block in ("S", "A"):
            key = f"{arm}_{block}"
            e = total(key+"_record")
            row = dict(beat_energy=total(key+"_beats")/beats, record_energy=e/n)
            if arm != "AE":
                dot = total(key+"_dot")
                base = total(f"AE_{block}_record")
                if not np.isclose(total(key+"_delta"), e+base-2*dot, rtol=0, atol=1e-9):
                    raise ValueError("AE perturbation energy mismatch")
                row.update(beat_rms=float(np.sqrt(total(key+"_beat_delta")/beats)),
                           record_rms=float(np.sqrt(total(key+"_delta")/n)),
                           cosine=float(dot/np.sqrt(base*e)) if base*e else None)
            blocks[key] = row
    return dict(n=n, beats=beats, peaks={k: int(total(k)) for k in
                ("accepted", "weak", "subscale", "core", "first_or_last", "edge", "core_edge")},
                delays={k: quantiles(k) for k in ("spread", "interior", "strong")},
                pre_h_energy=total("pre_h")/beats, post_h_energy=energy/beats,
                b2_moved=total("b2_shift")/total("b2") if total("b2") else None,
                phase_moved=total("phase_shift")/energy if energy else None,
                transfer_to_A=total("moved_to_A")/energy if energy else None,
                over_one=int(total("over_one")), max_b2=float(d["max_b2"][mask].max()), blocks=blocks)


def _strata(d):
    beats = d["beats"]
    # Disjoint bins per axis. The two quality flags are independent of the strong-peak definition.
    return dict(support=np.digitize(beats, [1, 5, 10, 15]),
                strong=np.where((beats == 0) | (d["strong"] < 0), 0,
                                1 + (d["strong"] > 20).astype(int) + (d["strong"] > 40)),
                edge=np.where(beats == 0, 0, 1 + (d["edge"] > 0)),
                low=np.where(beats == 0, 0, 1 + (4*(d["weak"]+d["subscale"]) >= d["accepted"])),
                shift=np.where(beats == 0, 0, 1 + (5*d["phase_shift"] >= d["AE_S_beats"]+d["AE_A_beats"])))


LEVELS = dict(support=["none", "1-4", "5-9", "10-14", "15+"],
              strong=["unavailable", "0-20", "(20,40]", ">40"],
              edge=["none", "interior_only", "any_edge"],
              low=["none", "<25%", ">=25%"], shift=["none", "<20%", ">=20%"])


def _endpoints(truth, scores):
    """AE gains against each reference, apportioned separately by positive and negative endpoint."""
    if (truth.dtype != np.bool_ or truth.ndim != 1 or scores.shape != (len(HEADS), len(truth))
            or not np.isfinite(scores).all() or truth.all() or not truth.any()):
        raise ValueError("Invalid AE phase comparison")
    mass = np.zeros((len(truth), len(REFS), 2), dtype=np.int64)
    pos, neg = np.flatnonzero(truth), np.flatnonzero(~truth)
    ix = [HEADS.index(k) for k in REFS]
    for start, cost in _loss_blocks(truth, scores):
        gain = cost[ix] - cost[HEADS.index("AE")]
        for j, direction in enumerate((gain, -gain)):
            delta = np.maximum(0, direction)
            mass[pos[start:start+cost.shape[1]], :, j] = delta.sum(2).T
            mass[neg, :, j] += delta.sum(1).T
    if not np.array_equal(mass[truth].sum(0), mass[~truth].sum(0)):
        raise ValueError("AE endpoint sums differ")
    return mass


def _partition(truth, scores, bins):
    mass = _endpoints(truth, scores)
    cells = {}
    for axis, labels in LEVELS.items():
        if not np.isin(bins[axis], np.arange(len(labels))).all():
            raise ValueError("Unrecognized audit stratum")
        cells[axis] = []
        for j in range(len(labels)):
            sides = []
            for side in (truth, ~truth):
                m = (bins[axis] == j) & side
                sides.append([int(m.sum()), *(mass[m].sum(0).ravel().tolist())])
            cells[axis].append(sides)
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()), cells=cells)


def _outcomes(y, fold, bins, locked):
    panels = {k: [] for k in GROUPS}
    for i in FOLDS:
        held = fold == i
        t = y[held].astype(bool)
        raw, _ = _load(HEADS, i, t.shape, locked)
        all_rows = np.ones(len(t), dtype=bool)
        for group, col, keep in (("STTC", 2, all_rows), ("STTC_MI", 2, t[:, 1]),
                                 ("HYP", 4, all_rows), ("HYP_no_STTC", 4, ~t[:, 2])):
            local = {k: v[held][keep] for k, v in bins.items()}
            panels[group].append(_partition(t[keep, col], raw[:, keep, col], local))
    return panels


def effects(panel, axis, level, side, ref):
    """Report total net, conditional within-cell gains and additive contributions to full AUROC."""
    j = 1 + 2*REFS.index(ref)
    fixed, introduced, rates, share = 0., 0., [], []
    for row in panel:
        cell = row["cells"][axis][level][side]
        other = row["negative" if side == 0 else "positive"]
        n = cell[0] * other
        gain = (cell[j]-cell[j+1])/2
        fixed += cell[j]/2
        introduced += cell[j+1]/2
        rates.append(gain/n if n else None)
        share.append(gain/(row["positive"]*row["negative"]))
    return dict(fixed=fixed, introduced=introduced, net=fixed-introduced, contributions=share,
                conditional=rates, mean_rate=float(np.mean(rates)) if None not in rates else None,
                mean_contribution=float(np.mean(share)))


def check_public(report):
    if (report["split"] != "fit" or tuple(report["references"]) != REFS or report["levels"] != LEVELS
            or set(report["outcomes"]) != set(GROUPS) or set(report["max_error"]) !=
            {"code", "shrink", "identity", "energy"}
            or not all(0 <= x < TOL for x in report["max_error"].values())):
        raise ValueError("Invalid AE phase ledger")
    data = report["supported"]
    if (data["n"] != 17054 or report["missing"] != 18 or len(report["folds"]) != len(FOLDS)
            or data["n"] != sum(t["n"] for t in report["folds"])
            or data["beats"] != sum(t["beats"] for t in report["folds"])
            or list(report["leads"]) != list(LEAD_NAMES)):
        raise ValueError("AE phase support mismatch")
    for k, field in enumerate(("accepted", "edge", "subscale", "weak")):
        if sum(lead[k] for lead in report["leads"].values()) != data["peaks"][field]:
            raise ValueError("AE lead count mismatch")
    for row in (data, *report["folds"], *report["by_support"], *report["by_delay"]):
        if row is None:
            continue
        e = row["post_h_energy"]
        if not (0 <= e <= row["pre_h_energy"] and 0 <= row["over_one"] <= 12*row["beats"]):
            raise ValueError("AE normalization mismatch")
        for arm in ("AE", "AEsort"):
            total = sum(row["blocks"][arm+"_"+k]["beat_energy"] for k in ("S", "A"))
            if abs(total-e) >= TOL:
                raise ValueError("AE energy changed")
    cases = _read("orientation_cases")["groups"]
    for group, panel in report["outcomes"].items():
        for row, previous in zip(panel, cases[group]["folds"], strict=True):
            p, n = row["positive"], row["negative"]
            if p != previous["positive"] or n != previous["negative"] or set(row["cells"]) != set(LEVELS):
                raise ValueError("AE endpoint population mismatch")
            for axis, cells in row["cells"].items():
                x = np.asarray(cells)
                if (x.shape != (len(LEVELS[axis]), 2, 1+2*len(REFS)) or x.dtype.kind not in "iu"
                        or np.any(x < 0) or x[:, :, 0].sum(0).tolist() != [p, n]
                        or np.any(x[:, :, 1::2]+x[:, :, 2::2] > 2*x[:, :, :1]*np.array([[n], [p]]))):
                    raise ValueError("Invalid AE endpoint counts")
                for j, ref in enumerate(REFS):
                    gains = x[:, :, 1+2*j:3+2*j].sum(0)
                    old, new = previous["arms"][ref], previous["arms"]["AE"]
                    if not np.array_equal(gains[0], gains[1]) or gains[0, 0]-gains[0, 1] != 2*(
                            old["loss"] - new["loss"]):
                        raise ValueError("AE phase cell sum differs from published pairing")
                    change = old["vs"]["AE"] if ref != "AC" else new["vs"]["AC"]
                    expected = [2*change["fixed"], 2*change["introduced"]]
                    if gains[0].tolist() != (expected if ref == "AC" else expected[::-1]):
                        raise ValueError("AE repair and damage totals differ")


def audit():
    locked = orientation.locked()
    y, fold = observe.index()
    d, errors = _replay(fold)
    valid = d["beats"] > 0
    bins = _strata(d)
    summary = _summary(d, valid)
    print("AE phase", summary, flush=True)
    return dict(split="fit", references=list(REFS), levels=LEVELS,
                layout="Each level has positive, negative rows. Each row starts with record count, "
                       "then AE repairs and introductions in half-pair units versus each reference. "
                       "Each side separately reconstructs all same-fold pairs.",
                lead_fields=["accepted", "edge", "subscale", "weak", "strong_interior_with_peer",
                             "signed_sum_ms", "absolute_sum_ms", "over_20ms"],
                max_error=errors, missing=int((~valid).sum()), supported=summary,
                leads=dict(zip(LEAD_NAMES, d["by_lead"].sum(0).T.tolist(), strict=True)),
                folds=[_summary(d, valid & (fold == i)) for i in FOLDS],
                by_support=[_summary(d, bins["support"] == i) for i in range(1, 5)],
                by_delay=[_summary(d, bins["strong"] == i) for i in range(1, 4)],
                outcomes=_outcomes(y, fold, bins, locked))


if __name__ == "__main__":
    with threadpool_limits(1):
        result = audit()
    check_public(result)
    publish("ae_phase", result)
