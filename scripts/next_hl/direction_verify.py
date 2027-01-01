"""Independent recomputation from full fit strips and tests of mirrored-pair invariants."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import fisher_repeat, nested, observe, occupancy_design
from .c_cube import publish
from .direction import NAMES
from .split import FOLDS

SAMPLE = 32
TOL = 2e-10
WIDTHS = (408, 408, 408, 408, 408, 24, 384, 0)


def _scaled(r, prior):
    """Scale one independent occupancy/scatter block at a time."""
    out = []
    for block, weight in ((r[:24], prior), (r[24:], np.repeat(prior, 16))):
        x = block / np.sqrt(weight)
        g = x / np.sqrt(abs(x) + 1 / 980)
        out.append(g / (np.sqrt(2.) * max(np.linalg.norm(g), 1e-12)))
    return np.concatenate(out)


def _moments(r, prior):
    """Explicit time reversal and endpoint swaps. r has shape (beats,16,408)."""
    flipped = np.arange(16)
    for i in (0, 3, 5, 6):
        flipped[i], flipped[15-i] = 15-i, i
    if not np.array_equal(np.sort(flipped), np.arange(16)) or flipped[:8].sum() != flipped[8:].sum():
        raise ValueError("Unbalanced orientation control")

    def deltas(a):
        return a[:, 15:7:-1] - a[:, :8]

    d = deltas(r)
    alt = deltas(r[:, flipped])
    if not np.array_equal(abs(d), abs(alt)):
        raise ValueError("Changed pair magnitude")

    def average(x):
        return x.reshape(-1, 408).mean(0)

    def weighted(x):
        m, a = average(x), average(abs(x))
        ratio = np.divide(abs(m), a, out=np.zeros_like(m), where=a > 0)
        if not np.all((0 <= ratio) & (ratio <= 1 + 1e-12)):
            raise ValueError("Agreement ratio out of range")
        return m * ratio

    values = (weighted(d), weighted(alt), average(abs(d)), average(d), average(r))
    codes = {name: _scaled(v, prior) for name, v in zip(NAMES[:5], values, strict=True)}
    return dict(**codes, ABq=codes["AB"][:24], ABs=codes["AB"][24:], ABoff=np.empty(0))


def _direct(inf, wave, dictionary, ticks):
    windows = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1])
    if len(windows) < 5 or windows.size == 980:
        if ticks != 0 and ticks != 980:
            raise ValueError("Missing support mismatch")
        return None
    if windows.size != ticks or len(np.unique(windows)) != ticks:
        raise ValueError("Changed fit windows")
    # Use the original T implementation on all 980 rows before selecting any slots.
    desc = inf.sample_descriptors(wave, inf.CENTERS)
    z = inf.whiten(desc, dictionary["pca_mean"], dictionary["pca_whitening"])
    prior = dictionary["gmm_priors"]
    mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
    post = inf.posterior(z, prior, mu, var)
    indices = windows[:, :16].reshape(-1)
    q = post[indices]
    u = (z[indices, None] - mu) / np.sqrt(var)
    s = q[:, :, None] * (u ** 2 - 1)
    return _moments(np.column_stack((q, s.reshape(len(q), -1))).reshape(-1, 16, 408), prior)


def validate(rows):
    if [r["outer"] for r in rows] != list(FOLDS):
        raise ValueError("Invalid outer panels")
    for row in rows:
        if (row["direct"] != SAMPLE or not row["support"] >= SAMPLE or row["missing"] < 0
                or set(row["errors"]) != set(NAMES) or any(not 0 <= e < TOL for e in row["errors"].values())
                or set(row["perturbations"]) != set(NAMES[1:5])):
            raise ValueError("Invalid observations")
        for change in row["perturbations"].values():
            if (not 0 <= change["changed"] <= row["support"] or not 0 <= change["rms_norm"] <= 2 + TOL
                    or not -1-TOL <= change["mean_dot"] <= 1+TOL):
                raise ValueError("Invalid perturbation")
    total = {k: sum(r[k] for r in rows) for k in ("support", "missing", "direct")}
    if total != dict(support=17046, missing=26, direct=160):
        raise ValueError("Unexpected grouped-fit support")
    return dict(**total, max_error=max(max(r["errors"].values()) for r in rows))


def audit():
    from . import direction_design as design
    nested.verify_inputs()
    observe.verify_raw()
    _, fold = observe.index()
    ticks, _ = occupancy_design.support(fold)
    raw, dictionaries = observe.raw_data(), observe.dictionaries()
    rows = []
    if tuple(design.width(n) for n in NAMES) != WIDTHS:
        raise ValueError("Design width mismatch")
    for i in FOLDS:
        ids, codes = design.read((i,), fold, outer_only=True)
        if not np.array_equal(ids, np.flatnonzero(fold == i)):
            raise ValueError("Changed held-out strip order")
        supported = (ticks[ids] >= 200) & (ticks[ids] < 980)
        valid, missing = np.flatnonzero(supported), np.flatnonzero(~supported)
        selected = valid[np.linspace(0, len(valid)-1, SAMPLE, dtype=int)]
        if len(np.unique(selected)) != SAMPLE:
            raise ValueError("Duplicate verification sample")
        errors = dict.fromkeys(NAMES, 0.)
        d = dictionaries[str(i)]
        with observe.package() as pkg:
            for j in np.r_[selected, missing]:
                expected = _direct(pkg.inference, raw[ids[j]], d, ticks[ids[j]])
                if supported[j] != (expected is not None):
                    raise ValueError("Wrong fallback")
                for k in NAMES:
                    if expected is None:
                        if codes[k][j].any():
                            raise ValueError("Nonzero missing code")
                        continue
                    err = float(np.max(abs(expected[k] - codes[k][j]), initial=0.))
                    if not err < TOL:
                        raise ValueError(f"Independent waveform replay failed for {k}: {err}")
                    errors[k] = max(errors[k], err)
        for k, width in zip(NAMES, WIDTHS, strict=True):
            if codes[k].shape != (len(ids), width) or not np.isfinite(codes[k]).all():
                raise ValueError("Malformed held-out block")
            with _modules(_compile("inference.py", design.source(k))) as pkg:
                for j in missing:
                    vector = pkg.inference.features(raw[ids[j]], d)
                    if vector.shape != (3350+width,) or vector[1895:2711+width].any():
                        raise ValueError("Single-record fallback failed")
        if not np.array_equal(np.column_stack((codes["ABq"], codes["ABs"])), codes["AB"]):
            raise ValueError("Changed scale upon block deletion")
        perturbations = {}
        x = codes["AB"][valid]
        for k in NAMES[1:5]:
            y = codes[k][valid]
            norm = np.linalg.norm(x - y, axis=1)
            perturbations[k] = dict(changed=int((norm > TOL).sum()),
                                    rms_norm=float(np.sqrt(np.mean(norm**2))),
                                    mean_dot=float(np.mean((x*y).sum(1))))
        rows.append(dict(outer=i, direct=SAMPLE, support=len(valid), missing=len(missing), errors=errors,
                         perturbations=perturbations))
        print(i, len(valid), len(missing), max(errors.values()), flush=True)
    return dict(folds=rows, summary=validate(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("direction_verify", audit())
