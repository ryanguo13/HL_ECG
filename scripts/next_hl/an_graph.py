"""AN voltage and graph audit on grouped fit. Keep row diagnostics in memory only."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from policies.candidates.next_an.features import _an_graphs
from . import observe, transport, transport_fit as fit
from .ak_beats import _cos, _windows
from .an_graph_summary import summarize
from .c_cube import publish

I, J = np.triu_indices(12, 1)
TOL = 2e-10


def _power(x):
    return np.sum(x*x)


def _ratio(x, y):
    return x/y if y > 1e-24 else np.nan


def _graph(x):
    """Inspect the weight decomposition on the 66 edges, including masked leads."""
    graphs, energy, center, p, _, gain = _an_graphs(x)
    valid = energy > 1e-12
    weak = ~valid | (energy < energy.sum()/144.)
    pair = weak[I] | weak[J]
    cdf = p.cumsum(1)[:, :-1]
    gap = (cdf[I]-cdf[J])*(gain[I]*gain[J])[:, None]
    shape = gap-gap.mean(1, keepdims=True)
    edge, _, flat = graphs[:, I, J]
    part = np.mean(shape*shape, axis=1)
    if (np.max(abs(abs(gap.mean(1))-flat)) >= TOL
            or np.max(abs(edge**2-flat**2-part)) >= TOL):
        raise ValueError("AN centroid or CDF energy mismatch")
    lap = (np.eye(12)*graphs.sum(2)[:, :, None]-graphs)/11.
    if np.max(abs(lap.sum(2))) >= TOL:
        raise ValueError("Nonzero AN row sum")
    return dict(graphs=graphs, lap=lap, edge=edge, shape=shape, center=center,
                flat=flat, gain=gain, weak=weak, pair=pair, energy=energy)


def _block(x, h, graph):
    """Separate degree and neighbor terms before AN's final length matching."""
    g = graph
    w = g["graphs"][0]/11.
    degree = w.sum(1)
    own, other = h*degree, h @ w
    raw = h @ g["lap"]
    z = raw[0]
    mean = h.mean(1, keepdims=True)
    rest = h-mean
    if (max(np.max(abs(z-(own-other))), np.max(abs(z-rest @ g["lap"][0])),
            np.max(abs(raw.sum(2)))) >= TOL
            or abs(_power(z)-_power(own)-_power(other)+2*np.sum(own*other)) >= TOL):
        raise ValueError("AN voltage decomposition drift")
    norms = np.linalg.norm(raw.reshape(3, -1), axis=1)
    codes = np.zeros_like(raw)
    if norms.min() > 1e-10:
        length = norms[0]/np.sqrt(2.*(norms[0]**2+1./144.))
        codes = raw*(length/norms)[:, None, None]
    dif = codes[1:]-codes[0]
    weak, edge, flat = g["weak"], g["edge"], g["flat"]
    # Linear lead identity aVR+aVL+aVF=0. If exact, the lost common
    # voltage is minus the mean of those three centered leads.
    mv = np.median(x, axis=0)
    augmented = slice(3, 6)
    obs = dict(
        weak=weak.mean(), weak_edge=_ratio(_power(edge[g["pair"]]), _power(edge)),
        weak_output=_ratio(_power(z[:, weak]), _power(z)),
        weak_voltage=_ratio(_power(h[:, weak]), _power(h)),
        power=g["energy"].sum()/len(x), gain=g["gain"].mean(),
        centroid=_ratio(_power(flat), _power(edge)),
        shape=_ratio(_power(g["shape"])/g["shape"].shape[1], _power(edge)),
        degree=degree.mean(), edge2=_power(edge), flat2=_power(flat),
        voltage2=_power(h), mean2=12*_power(mean), mean_share=_ratio(12*_power(mean), _power(h)),
        mv_mean2=12*_power(mv.mean(1)), mv2=_power(mv),
        mv_aug_error2=12*_power(mv[:, augmented].mean(1)),
        aug_error2=12*_power(h[:, augmented].mean(1)),
        own2=_power(own), other2=_power(other), inner=np.sum(own*other), output2=_power(z),
        align=_cos(own, other), align_own=_cos(z, own), align_other=_cos(z, other),
        align_voltage=_cos(z, h), align_rest=_cos(z, rest),
        code2=_power(codes[0]), turn2=_power(dif[0]), flat_delta2=_power(dif[1]),
        turn_cos=_cos(codes[0], codes[1]), flat_cos=_cos(codes[0], codes[2]))
    # One column per lead, with the degree already divided by eleven.
    for key, v in (("degree", degree), ("weak", weak), ("own2", np.sum(own**2, 0)),
                   ("other2", np.sum(other**2, 0)), ("output2", np.sum(z**2, 0)),
                   ("inner", np.sum(own*other, 0))):
        obs.update({f"lead_{key}_{j}": value for j, value in enumerate(v)})
    return dict(h=h, mean=mean, rest=rest, own=own, other=other, z=z, codes=codes, dif=dif,
                degree=degree, g=g, norms=norms, obs=obs)


def _measure(q, r):
    offsets = _al_offsets(q), _al_offsets(r)
    a, b = _al_interpolate(q, offsets[0]), _al_interpolate(r, offsets[1])
    u = a/np.sqrt(np.sum(a*a, 2, keepdims=True)+12.*.05**2)
    t = np.tanh(b/.1)
    v = t/np.sqrt(1.+np.sum(t*t, 2, keepdims=True))
    # Each block name denotes the measured voltage. Its graph uses the other window.
    out = [_block(a, np.median(u, 0), _graph(b[:, :6])),
           _block(b, np.median(v, 0), _graph(a[:, -8:]))]
    for x, d, block in zip((q, r), offsets, out, strict=True):
        block["obs"].update(amp=np.sqrt(np.mean(x*x)), motion=np.sqrt(np.mean(d*d)),
                            clip_start=np.mean(d[:, 0] > 0), clip_end=np.mean(d[:, 1] < 0),
                            bound=np.mean(abs(d) == 1.))
    return out


def _repeat(a, b):
    """Bilinear difference of the actual, unscaled product across independent halves."""
    ga, gb = a["g"], b["g"]
    l, m = ga["lap"][0], gb["lap"][0]
    x, y = a["h"], b["h"]
    voltage = (x-y) @ ((l+m)/2)
    graph = ((x+y)/2) @ (l-m)
    total = a["z"]-b["z"]
    if np.max(abs(total-voltage-graph)) >= TOL:
        raise ValueError("AN split decomposition drift")
    out = {name: _cos(a[name], b[name]) for name in ("h", "mean", "rest", "own", "other", "z")}
    for name in ("edge", "flat", "gain", "energy"):
        u, v = ga[name], gb[name]
        out[name] = _cos(u-u.mean(), v-v.mean())
    out.update(local_diff=_cos(np.diff(x, axis=0), np.diff(y, axis=0)),
               chest_diff=_cos(np.diff(x[:, 6:], axis=0), np.diff(y[:, 6:], axis=0)),
               shape=_cos(ga["shape"], gb["shape"]),
               degree=_cos(a["degree"]-a["degree"].mean(), b["degree"]-b["degree"].mean()),
               turn_delta=_cos(a["dif"][0], b["dif"][0]), flat_delta=_cos(a["dif"][1], b["dif"][1]),
               voltage2=_power(voltage), graph2=_power(graph), cross=2*np.sum(voltage*graph),
               total2=_power(total), energy2=_power(a["z"])+_power(b["z"]))
    for key in ("amp", "motion", "clip_start", "clip_end", "power", "code2"):
        u, v = a["obs"][key], b["obs"][key]
        out[key+"_gap"], out[key+"_sum"] = abs(u-v), u+v
    return out


def _verify(block, codes, reference):
    g = block["g"]
    expected = np.column_stack((block["norms"], np.full(3, block["obs"]["code2"]),
                                np.sum(block["codes"]**2, axis=(1, 2)),
                                np.sum((block["codes"]-block["codes"][0])**2, axis=(1, 2)),
                                np.tile(np.r_[g["energy"], g["center"]], (3, 1)),
                                g["graphs"][:, I, J]))
    error = max(np.max(abs(block["codes"].reshape(3, -1)-codes)),
                np.max(abs(expected-reference[:, 3:])))
    if not error < TOL or reference[:, 1:3].any():
        raise ValueError("AN replay drift or unexpected fallback")
    return error


def _record(wave, codes, reference):
    q, r, span, row = _windows(wave)
    k = len(q)
    if not np.all(reference[..., 0] == k):
        raise ValueError("AN beat count mismatch")
    if k < 5:
        if codes.any() or reference[..., 2:].any() or np.any(reference[..., 1] != (k > 0)):
            raise ValueError("AN short-strip fallback changed")
        return row, 0.
    if not np.all(span[:, 2]-span[:, 1] == 22.):
        raise ValueError("Changed separation of I segments")
    error = 0.
    for j, (s, block) in enumerate(zip("QR", _measure(q, r), strict=True)):
        columns = slice(0, 192) if j == 0 else slice(192, 336)
        error = max(error, _verify(block, codes[:, columns], reference[:, j]))
        block["obs"]["width"] = np.median(span[:, 2*j+1]-span[:, 2*j])
        row.update({s+"_"+name: val for name, val in block["obs"].items()})
    if k >= 10:
        for tag, left, right in (("odd", slice(None, None, 2), slice(1, None, 2)),
                                 ("half", slice(None, k//2), slice(k//2, None))):
            first, last = _measure(q[left], r[left]), _measure(q[right], r[right])
            for s, a, b in zip("QR", first, last, strict=True):
                row.update({tag+"_"+s+"_"+key: val for key, val in _repeat(a, b).items()})
    return row, error


def _shard(job):
    ids, expected, reference = job
    with threadpool_limits(1):
        return ids, [_record(*args) for args in zip(observe.raw_data()[ids], expected, reference, strict=True)]


def replay():
    locks = transport.locked()
    y, fold, _ = fit._inputs()
    stats = np.empty((len(y), 3, 2, len(fit.design.STATS)))
    valid, codes = fit.design._read(fold, codes=True, diagnostics=stats)
    seen, data, error = np.zeros(len(y), bool), {}, 0.
    with ProcessPoolExecutor(4) as pool:
        jobs = ((ids, np.stack([codes[k][ids, 336:] for k in fit.design.CODES[:3]], 1), stats[ids])
                for _, ids in observe.chunks(fold))
        for j, (ids, records) in enumerate(pool.map(_shard, jobs), 1):
            if seen[ids].any() or len(np.unique(ids)) != len(ids):
                raise ValueError("Repeated AN holdout")
            seen[ids] = True
            for i, (rec, err) in zip(ids, records, strict=True):
                error = max(error, err)
                for key, val in rec.items():
                    if key not in data:
                        data[key] = np.full(len(y), np.nan)
                    data[key][i] = val
            if j % 10 == 0:
                print("AN graph shards", j, "max error", error, flush=True)
    beats = data["beats"]
    if (not seen.all() or not np.array_equal(valid, beats > 0) or beats.sum() != 195714
            or len(beats) != 17072 or np.sum(beats >= 5) != 17033 or np.sum(beats >= 10) != 13309):
        raise ValueError("AN support changed")
    return summarize(data, y.astype(bool), fold, locks, float(error))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("an_graph", replay())
