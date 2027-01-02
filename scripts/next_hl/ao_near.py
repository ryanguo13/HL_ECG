"""Compare paired distances within AO's original waveforms, not a candidate encoding."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from policies.candidates.next_ao.features import _ao_predict
from . import innovation, innovation_design, innovation_fit, observe
from .af_threshold import _arm
from .ak_beats import _windows
from .an_local import _triples
from .ao_wave import _groups
from .c_cube import publish
from .split import FOLDS


def _part(ids):
    waves = observe.raw_data()
    picked = []
    with threadpool_limits(1):
        for i in ids:
            q, r, _, stats = _windows(waves[i])
            s = []
            for z in (q, r):
                p = _ao_predict(_al_interpolate(z, _al_offsets(z)))[1]
                s.append(np.median(p, 0))
            picked.append((np.vstack(s), (stats['noise'], stats['drift'])))
    return ids, *[np.array(z) for z in zip(*picked, strict=True)]


def _dist(a, b):
    """Chord distance between two unit waveforms. Both-zero convention is zero."""
    def normalize(x):
        d = np.linalg.norm(x, axis=1, keepdims=True)
        return np.divide(x, d, out=np.zeros_like(x), where=d > 1e-12)
    return np.linalg.norm(normalize(a)-normalize(b), axis=1)


def _proportions(a, b):
    """RMS variation distance between relative amplitudes at jointly active phases."""
    x, y = abs(a), abs(b)
    m, n = x.sum(2), y.sum(2)
    d = .5*np.sum(abs(x/np.maximum(m[:, :, None], 1e-12)-y/np.maximum(n[:, :, None], 1e-12)), 2)
    w = m*n
    return np.sqrt(np.sum(w*d*d, 1)/np.maximum(w.sum(1), 1e-24))


def _rms(p):
    return np.hstack([np.sqrt(np.mean(s**2, 1)) for s in (p[:, :15], p[:, 15:])])


def _summary(tri, rms, sig, code, h, noise):
    d = []
    for other in (1, 2):
        i, j = tri[:, 0], tri[:, other]
        out = []
        for sl in (slice(0,15), slice(15,None)):
            out.append(_proportions(sig[i, sl], sig[j, sl]))
        out.append(np.mean(abs(np.log((rms[i]+.005)/(rms[j]+.005))), 1))
        for section in (code[:, :192], code[:, 192:336], h[:, 93:285], h[:, 351:495], h[:, 495:],
                        code[:, 336:528].reshape(len(h), -1, 12)[:, :-1, :6].reshape(len(h), -1),
                        code[:, 528:].reshape(len(h), -1, 12)[:, :-1, :6].reshape(len(h), -1)):
            out.append(_dist(section[i], section[j]))
        out.extend(abs(noise[i]-noise[j]).T)
        d.append(np.stack(out, 1))
    wrong, right = d
    both = np.vstack(d)
    return dict(used=len(tri), distinct=len(np.unique(tri)), median=np.median(d, axis=1).tolist(),
                nearer_wrong=(wrong < right).sum(0).tolist(), nearer_right=(wrong > right).sum(0).tolist(),
                correlations=spearmanr(both, axis=0).statistic[:2].tolist())


def audit():
    innovation.locked()
    y, fold, h = innovation_fit._inputs()
    observe.verify_raw()
    code = innovation_design.load((0,), fold)['AO']
    good = innovation_design.diagnostics(fold)[:, 0, 0, 0] >= 10
    sig = np.zeros((len(fold), 26, 6))
    noise = np.zeros((len(fold), 2))
    with ProcessPoolExecutor(max_workers=5) as pool:
        for ids, p, n in pool.map(_part, np.array_split(np.flatnonzero(good), 80)):
            sig[ids], noise[ids] = p, n
    rms = _rms(sig)
    folds = []
    for i in FOLDS:
        test = good & (fold == i)
        sub = good[fold == i]
        labels = y[test].astype(bool)
        row = {}
        for name, j, pos, neg in _groups(labels):
            if name not in ('H', 'S'):
                continue
            raw = np.stack([_arm(k, i)[0][sub, j] for k in ('AObase','AO','AOq','AOr','AOshift','AOsort')])
            tri = np.array(list(_triples(raw, pos, neg, labels, np.log(rms[test]+.005))))
            row[name] = _summary(tri, rms[test], sig[test], code[test], h[test], noise[test])
            row[name]['gaps'] = np.median(abs(raw[0, tri[:, :1]]-raw[0, tri[:, 1:]]), axis=0).tolist()
        folds.append(row)
    return dict(names=['proportions_Q','proportions_R','log_RMS','AL_Q','AL_R','H_phase','r','qr',
                       'AO_P_Q','AO_P_R','noise','drift'], available=int(good.sum()), folds=folds)


if __name__ == '__main__':
    with threadpool_limits(1):
        publish('ao_near', audit())
