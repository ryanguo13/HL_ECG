"""Replay grouped-fit STTC among MI records. No learning or new observations."""

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES
from policies.candidates.next_i.features import features as i_features
from policies.candidates.next_p.features import _p_power
from policies.candidates.next_v.features import _v_blocks
from . import conditional, constraint, enrichment, nested, observe, p_shards
from .ab_margins import _orders
from .c_cube import publish
from .constraint_pairs import _load
from .energy_overlap import _histogram
from .energy_paths import _auc
from .fisher_neighbors import _minimum, _scaled
from .order_ledger import _read
from .split import FOLDS


MI, STTC = map(SUPERCLASS_NAMES.index, ("MI", "STTC"))
ARMS = ("Irel", "K", "P", "AC")
ALIASES = ("Vraw", "AD")
TERMS = ("T+H", "r", "qr", "P", "F", "Z")
ATOL = 2e-10
STATES = ("shared_wrong", "shared_correct", "P_fixed", "P_lost")
VIEWS = ("morph", "r", "qr", "r_1_4", "r_5_8", "r_9_12", "qr_1_4", "qr_5_8", "qr_9_12")


def _parts(name, i, t, h, p, v, raw):
    """Recover contributions in original units, skipping only certified zero columns."""
    with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
        coef, bias = data["coef"], data["bias"]
    extra = {"Irel": 0, "K": 0, "P": 408, "Vraw": 816, "AC": 1776, "AD": 2352}[name]
    if (coef.shape != (1895 + extra + 639, 5) or bias.shape != (5,)
            or not np.isfinite(coef).all() or not np.isfinite(bias).all()):
        raise ValueError("Changed STTC head layout")
    if name != "Irel" and coef[-639:][~constraint.specification("K")[0]].any():
        raise ValueError("Unexpected Irel coefficient")
    w = coef[:, STTC]
    result = np.zeros((len(t), len(TERMS)))
    result[:, 0] = t @ w[:1895] + h[:, :351] @ w[-639:-288] + bias[STTC]
    result[:, 1] = h[:, 351:495] @ w[-288:-144]
    result[:, 2] = h[:, 495:] @ w[-144:]
    if name == "P":
        result[:, 3] = p @ w[1895:-639]
    if extra >= 816:
        if w[2711:-639].any():
            raise ValueError("MI-only block entered STTC")
        result[:, 4] = v[:, :408] @ w[1895:2303]
        result[:, 5] = v[:, 408:] @ w[2303:2711]
    error = float(abs(result.sum(1) - raw).max())
    if not error < ATOL:
        raise ValueError("STTC scores failed to reconstruct")
    return result, error


def _replay(i, y, fold, h, locks):
    keep, train = fold == i, observe.training_indices(fold, (i,))
    labels = y[keep].astype(bool)
    all_raw = _load((*ARMS, *ALIASES), i, labels.shape, locks)[0][:, :, STTC]
    strips = p_shards.read((i,), fold, outer_only=True)
    np.testing.assert_array_equal(strips.ids, np.flatnonzero(keep))
    q, s, prior = strips.Q, strips.S, strips.prior
    p = np.column_stack((_p_power(q[:, 0], prior), _p_power(s[:, 0], prior))) / np.sqrt(2.)
    v = _v_blocks(("Vraw",), q, s, strips.ticks, prior, _p_power)["Vraw"]
    t = nested.t_matrix((i,), fold)
    x, a = t[keep], h[keep]
    results = [_parts(k, i, x, a, p, v, r) for k, r in zip((*ARMS, *ALIASES), all_raw, strict=True)]
    parts = np.stack([z for z, _ in results])
    same = float(max(abs(all_raw[4:] - all_raw[3]).max(), abs(parts[4:] - parts[3]).max()))
    ik = float(abs(all_raw[0] - all_raw[1]).max())
    if not same < ATOL or (i and not ik < ATOL):
        raise ValueError("Equivalent STTC heads drifted")
    mask = labels[:, MI]
    raw = all_raw[:, mask]
    truth = labels[mask, STTC]
    for scores in raw[4:]:
        np.testing.assert_array_equal(np.sign(scores[truth, None] - scores[~truth]),
                                      np.sign(raw[3, truth, None] - raw[3, ~truth]))
    supported = (strips.ticks[mask] > 0) & a[mask, 351:].any(1)
    # Deterministic, equispaced within each STTC label. Only the earlier I code is replayed.
    sample = np.concatenate([np.flatnonzero(held_class)[np.linspace(0, held_class.sum()-1, 16, dtype=int)]
                             for held_class in (truth, ~truth)])
    rows = strips.ids[mask][sample]
    waves = observe.raw_data()
    rechecked = np.stack([i_features(waves[k])[2] for k in rows])
    wave_error = float(abs(rechecked - h[rows, 351:]).max())
    if not wave_error < ATOL:
        raise ValueError("Irel r and qr failed to replay")
    checks = dict(replay=max(e for _, e in results), AC_aliases=same, Irel_K=ik,
                  wave_error=wave_error, missing=int((~supported).sum()))
    held = keep & y[:, MI].astype(bool)
    morph = np.column_stack((_scaled(np.column_stack((t[:, :583], t[:, 1351:])), train, held),
                             _scaled(h[:, :351], train, held))) / np.sqrt(2.)
    return truth, raw[:4], parts[:4, mask], morph, a[mask, 351:], supported, checks


def _states(gaps):
    """The first two states span four heads. The last two compare P and AC only."""
    loss2 = 1 - np.sign(gaps).astype(np.int8)
    change = loss2[2] - loss2[3]
    return (loss2.min(0), 2 - loss2.max(0), np.maximum(change, 0), np.maximum(-change, 0))


def _means(truth, raw, parts, weight):
    """Use endpoint multiplicities. Each ranking tie contributes one of two layers."""
    left, right = weight.sum(1), weight.sum(0)
    n = left.sum()
    if not n:
        return [0]
    matrix = np.column_stack((raw.T, parts[-1], parts[-1]-parts[2]))
    avg = (left @ matrix[truth] - right @ matrix[~truth]) / n
    return [float(n/2), int((left > 0).sum()), int((right > 0).sum()), *avg.round(10).tolist()]


def _balanced(good, bad, distances):
    """Expected nearest controls for independent equal-sized pools. First fit row wins ties."""
    if not len(good) or not len(bad) or np.intersect1d(good, bad).size:
        raise ValueError("Expected two nonempty disjoint pools")
    draw = min(len(good), len(bad))
    result = []
    for pool in (good, bad):
        w = _minimum(len(pool), draw)
        order = pool[np.argsort(distances[pool], kind="stable")]
        result.append((order[w > 0], w[w > 0]))
    return result


def _matched(truth, gaps, morph, phases, valid, parts):
    """Fix each positive. Compare nearest joint errors and joint successes in equal pools."""
    neg = np.flatnonzero(~truth)
    pos = np.flatnonzero(truth)
    correct, wrong = (gaps > 0).all(0), (gaps < 0).all(0)
    distances = cdist(morph[pos], morph[neg])
    estimates = []
    draws = []
    for j, query in enumerate(pos):
        pools = [np.flatnonzero(group[j] & valid[neg]) for group in (correct, wrong)]
        if not valid[query] or not all(map(len, pools)):
            continue
        draws.append(min(map(len, pools)))
        sides = []
        for ids, w in _balanced(*pools, distances[j]):
            diff = (phases[query] - phases[neg[ids]]).reshape(len(ids), 2, 3, 48)
            rms = np.sqrt((diff**2).mean(3))
            d = np.column_stack((distances[j, ids], np.sqrt((rms**2).mean(2)), rms.reshape(len(ids), 6)))
            delta = parts[query] - parts[neg[ids]]
            sides.append((d, w, w @ np.column_stack((d, delta))))
        (a, u, g), (b, v, z) = sides
        # The smaller pool is drawn in full, so at least one of u and v is a singleton.
        closer = np.sum((.5 + .5*np.sign(a[:, None] - b)) * u[:, None, None] * v[None, :, None],
                         axis=(0, 1))
        estimates.append(np.r_[g, z, closer])
    if not estimates:
        raise ValueError("No eligible matched controls")
    m = len(VIEWS) + len(TERMS)
    row = np.mean(estimates, axis=0).round(10)
    return dict(positives=len(draws), median_draw=float(np.median(draws)),
                correct=row[:m].tolist(), wrong=row[m:2*m].tolist(), wrong_closer=row[2*m:].tolist())


def _effects(truth, raw, parts):
    pairs = int(truth.sum() * (~truth).sum())
    out = {}
    for j, ref in enumerate(ARMS[:-1]):
        increments = parts[-1] - parts[j]
        out[ref] = (_orders(truth, raw[j], raw[-1], increments) * pairs).round(7).tolist()
    end = raw[-1]
    f, z = parts[-1, :, 4:].T
    out["fixed"] = [round(2 * pairs * (_auc(truth, end) - _auc(truth, end - d)))/2
                    for d in (f, z, f+z)]
    return out


def _fold(i, y, fold, h, locks):
    truth, raw, parts, morph, phases, valid, checks = _replay(i, y, fold, h, locks)
    gaps = raw[:, truth, None] - raw[:, None, ~truth]
    hist = _histogram(gaps < 0) + _histogram(gaps <= 0)
    margins = [_means(truth, raw, parts, m) for m in _states(gaps)]
    matched = _matched(truth, gaps, morph, phases, valid, parts[-1])
    return dict(outer=i, checks=checks, rank2=hist.tolist(), margins=margins,
                effects=_effects(truth, raw, parts), matched=matched)


def check_public(report):
    """Check against the published group totals without private predictions or waveforms."""
    if (report["split"] != "fit" or report["arms"] != list(ARMS) or report["terms"] != list(TERMS)
            or report["states"] != list(STATES) or report["views"] != list(VIEWS)):
        raise ValueError("Changed grouped STTC layout")
    locks = {**_read("grouped_constraint")["folds"], **_read("grouped_conditional")["folds"]}
    bits = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1).astype(bool)
    for i, row in zip(FOLDS, report["folds"], strict=True):
        a = np.asarray(row["rank2"])
        check = row["checks"]
        if (row["outer"] != i or a.shape != (16,) or a.dtype.kind not in "iu" or (a < 0).any()
                or not all(0 <= check[k] < ATOL for k in ("replay", "wave_error", "AC_aliases"))
                or not (0 <= check["Irel_K"] < ATOL if i else check["Irel_K"] >= ATOL)):
            raise ValueError("Invalid STTC replay or histogram")
        actual = a @ bits / 2
        for j, k in enumerate(ARMS):
            ref = locks[k][i]["groups"]["STTC_MI"]
            if ref["pairs"]*2 != a.sum() or ref["loss"] != actual[j]:
                raise ValueError("Locked STTC counts changed")
            if k != "AC":
                values = np.asarray(row["effects"][k])
                if values.shape != (6,) or not abs(values.sum() - actual[j] + actual[-1]) < 1e-6:
                    raise ValueError("Incomplete STTC order average")
        for j, (margin, mass) in enumerate(zip(row["margins"], _states(1 - 2*bits.T), strict=True)):
            expected = a @ mass / 4
            if not expected or len(margin) != 19 or margin[0] != expected:
                raise ValueError("STTC state support changed")
            g = np.asarray(margin[3:])
            if (not np.isfinite(g).all() or abs(g[3]-g[4:10].sum()) > 5e-10
                    or abs(g[3]-g[2]-g[10:].sum()) > 5e-10
                    or (j == 2 and not g[2] <= 0 <= g[3]) or (j == 3 and not g[3] <= 0 <= g[2])):
                raise ValueError("Inconsistent STTC mean margins")
        match = row["matched"]
        pref = np.asarray(match["wrong_closer"])
        if (not (0 < match["positives"] <= min(r[1] for r in row["margins"][:2]))
                or not 1 <= match["median_draw"] <= ref["negative"]//2
                or pref.shape != (len(VIEWS),) or not ((0 <= pref) & (pref <= 1)).all()):
            raise ValueError("Invalid matched STTC support or preferences")
        for k, sign in (("correct", 1), ("wrong", -1)):
            values = np.asarray(match[k])
            if (values.shape != (len(VIEWS) + len(TERMS),) or not np.isfinite(values).all()
                    or (values[:len(VIEWS)] < 0).any() or sign * values[-len(TERMS):].sum() <= 0):
                raise ValueError("Invalid matched STTC gaps")


def analyze():
    h = constraint.audited_inputs(False)
    y, fold = observe.index()
    locks = {**constraint.published()["folds"], **conditional.locked(), **enrichment.locked()}
    rows = []
    for i in FOLDS:
        rows.append(_fold(i, y, fold, h, locks))
        print("STTC", i, rows[-1]["matched"]["positives"], flush=True)
    return dict(split="fit", arms=list(ARMS), states=list(STATES), terms=list(TERMS), views=list(VIEWS),
                definitions=dict(
                    rank2="Twice the aligned pair mass by raw error bits in arms order, MSB first.",
                    margins="State rows: pair mass, positives, negatives, four raw gaps, AC terms, "
                            "AC minus P term changes. Positive minus negative within fold.",
                    effects="Mean net repairs over every insertion order of term changes to AC. "
                            "Fixed: AC minus frozen deletions of F, Z and both.",
                    matched="Common strict correct and wrong negatives of one positive. Draw the "
                            "same number per pool. Match nearest by morphology. Rows give distances "
                            "in views order then AC gaps in terms order, equal weight per positive. "
                            "wrong_closer gives ties half credit."),
                folds=rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        report = analyze()
    check_public(report)
    publish("ad_sttc", report)
