"""F3. Fixed-scale morphology proxies from one 500 Hz strip in mV."""

import numpy as np
from scipy.ndimage import uniform_filter1d as _f3_smooth
from scipy.signal import find_peaks as _f3_peaks


INCLUDE_REDUNDANT_VOLTAGES = True
F3_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
F3_ZONES = {"septal": [6, 7], "anterior": [8, 9], "lateral": [4, 0, 11, 10],
            "inferior": [1, 5, 2]}
F3_GLOBAL = (
    "anchor_missing", "anchors_per_10", "rr_s", "qrs_100ms", "wide_qrs",
    "pr_missing", "pr_200ms", "long_pr", "qt_missing", "qt_400ms", "qtc_f_400ms",
    "axis_missing", "axis_cos", "axis_sin", "leftward", "rightward",
    "vcg_missing", "qrst_cos", "qrst_angle_90deg", "gradient_50mvms",
    "sokolow_lyon_3mv", "cornell_2mv", "cornell_product_200mvms", "paired_mv",
    "lateral_strain", "voltage_strain", "lateral_delay", "right_delay",
    "right_rsr", "right_terminal", "left_notch", "wide_discordance",
    "poor_r_progression", "r_loss_mv", "inferior_reciprocal", "lateral_reciprocal",
)
F3_PER_LEAD = (
    "r_mv", "s_mv", "rs_balance", "area_40mvms", "r_delay_60ms", "terminal_0p4mv",
    "q_depth_0p3mv", "q_width_40ms", "q_ratio", "notch", "st20_0p1mv",
    "st_slope_0p1mv", "st_curve_0p05mv", "t_0p25mv", "t_flat", "t_inverted",
    "t_asymmetry", "discordance",
)
F3_REGIONAL = ("q_pair", "q_width_pair", "st_up_pair", "st_down_pair", "t_inv_pair")
F3_REDUNDANT = (
    "peguero_3mv", "lewis_2mv", "sokolow_product_300mvms", "sokolow_excess_mv",
    "cornell_excess_mv",
)
EXTRA_NAMES: tuple[str, ...] = (
    tuple("f3." + name for name in F3_GLOBAL)
    + tuple(f"f3.{lead}.missing" for lead in F3_LEADS)
    + tuple(f"f3.{lead}.{name}" for lead in F3_LEADS for name in F3_PER_LEAD)
    + tuple(f"f3.{zone}.{name}" for zone in F3_ZONES for name in F3_REGIONAL)
    + (tuple("f3." + name for name in F3_REDUNDANT) if INCLUDE_REDUNDANT_VOLTAGES else ())
)


def _f3_anchors(x):
    # Normalize only the detector. A fast noisy channel or a single high
    # voltage cannot dominate the pooled slope signal or rescale the beat.
    lo, hi = x.min(axis=1), x.max(axis=1)
    ok = (lo >= -8) & (hi <= 8)
    ok[ok] = hi[ok] - lo[ok] > .025
    if not ok.all():
        x = x.copy()
        x[~ok] = 0
    slope = np.abs(x[:, 8::2] - x[:, :-8:2])
    peak = np.partition(slope, -24, axis=1)[:, -24]
    noise = np.abs(x[:, 1::4] - x[:, ::4]).mean(axis=1)
    ok &= (peak > .018) & (noise < .06) & (peak > 4 * noise)
    if ok.sum() < 2:
        return ok, None, 0.
    slope *= (ok / np.maximum(.05, peak))[:, None]
    env = _f3_smooth(np.minimum(slope, 1.5).sum(axis=0) / ok.sum(), 11)
    floor = np.median(env)
    height = max(.13, 2.8 * floor, .4 * np.partition(env, -50)[-50])
    peaks = _f3_peaks(env, height=height, distance=65, prominence=.08)[0]
    peaks = peaks[(peaks >= 80) & (peaks < 2350)]
    if peaks.size < 2:
        return ok, None, 0.
    # Center the energy of a QRS complex, reducing jumps between two flanks.
    delta = np.arange(-14, 15)
    weights = np.maximum(0., env[peaks[:, None] + delta] - floor) ** 2
    shift = (weights * delta).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
    centers = 2 * peaks + 4 + np.rint(2 * shift).astype(int)
    centers = centers[(centers >= 140) & (centers <= 4720)]
    if centers.size < 2:
        return ok, None, 0.
    return ok, centers, float(np.median(np.diff(centers))) / 500


def _f3_template(x, ok, centers):
    # Use up to nine beats distributed over the strip. Subtract the local
    # pedestal before the median, then refine PR baseline after delineation.
    if centers.size > 9:
        centers = centers[np.linspace(0, centers.size - 1, 9, dtype=int)]
    beats = x[:, np.arange(-140, 280)[:, None] + centers]
    beats[~ok] = 0
    beats -= beats[:, 80:100].mean(axis=1, keepdims=True)
    beat = _f3_smooth(np.median(beats, axis=-1, overwrite_input=True), 5, axis=1)
    velocity = np.abs(beat[:, 6:] - beat[:, :-6])
    gain = np.maximum(.08, velocity[:, 105:170].max(axis=1))
    speed = _f3_smooth((velocity / gain[:, None]).sum(axis=0), 5)
    # speed[k] is centered at beat[k+3]. Stop at a 20 ms quiet gap,
    # allowing short isoelectric pauses between Q, R and S deflections.
    top = 115 + speed[115:160].argmax()
    threshold = max(.095 * speed[top], 2.2 * np.median(speed[35:90]), .025 * ok.sum())
    if speed[top] <= threshold:
        return None
    active = np.flatnonzero(speed[80:195] > threshold) + 80
    gaps = np.flatnonzero(np.diff(active) > 10)
    left = gaps[active[gaps] < top]
    right = gaps[active[gaps] >= top]
    start = int(active[left[-1] + 1] if left.size else active[0]) + 5
    end = int(active[right[0]] if right.size else active[-1]) + 2
    if not 13 <= end - start <= 110:
        return None
    beat -= beat[:, start - 19:start - 5].mean(axis=1, keepdims=True)
    return beat, start, end


def _f3_intervals(beat, start, end, rr, count):
    # A low-frequency spatial envelope yields P onset and T end proxies.
    # Bound both searches by the local cycle to avoid the neighboring QRS.
    smooth = _f3_smooth(beat, 13, axis=1)
    mag = np.sqrt((smooth * smooth).sum(axis=0) / count)
    lo = max(0, start - int(min(130, rr * 180)))
    p = mag[lo:start - 13]
    pr = qt = 0.
    if p.size >= 20:
        apex = p.argmax()
        if p[apex] > .025 and 4 < apex < p.size - 3:
            base = np.flatnonzero(p[:apex] < .25 * p[apex])
            if base.size:
                pr = 2 * (start - lo - base[-1])
    lo = end + 30
    hi = min(beat.shape[1], start + int(min(290, rr * 420)))
    t = mag[lo:hi]
    if t.size >= 18:
        apex = t.argmax()
        if t[apex] > .035 and 2 < apex < t.size - 6:
            base = np.flatnonzero(t[apex:] < .18 * t[apex])
            if base.size:
                qt = 2 * (lo + apex + base[0] - start)
    # Retain signed T amplitude even if the end cannot be localized.
    tw = smooth[:, lo:max(lo + 1, hi)]
    pos = np.abs(tw).argmax(axis=1)
    rows = np.arange(12)
    signed = tw[rows, pos]
    early = tw[rows, np.maximum(0, pos - 22)]
    late = tw[rows, np.minimum(tw.shape[1] - 1, pos + 22)]
    asym = (early - late) * signed / (.01 + signed ** 2)
    return pr, qt, signed, asym, hi


def _f3_vectors(qrs_area, t_area, ok):
    # Quasi-orthogonal area vectors. Use the measured I and aVF axes plus V2
    # as an anterior proxy. No fitted transform or reconstructed electrodes.
    frontal = qrs_area[0], qrs_area[5] * (2 / np.sqrt(3))
    length = np.hypot(*frontal)
    axis_ok = ok[0] and ok[5] and length > 1.
    a, b = np.array(frontal) / length if axis_ok else (0., 0.)
    q = np.array((*frontal, qrs_area[7]))
    t = t_area[[0, 5, 7]] * (1., 2 / np.sqrt(3), 1.)
    q_mag, t_mag = np.linalg.norm(q), np.linalg.norm(t)
    vcg_ok = ok[0] and ok[5] and ok[7] and q_mag > 1. and t_mag > 1.
    cosine = angle = gradient = 0.
    if vcg_ok:
        cosine = np.clip(q @ t / (q_mag * t_mag), -1., 1.)
        angle = np.arccos(cosine) * (2 / np.pi)
        gradient = np.linalg.norm(q + t) / 50
    return (not axis_ok, a, b, max(0., -b) * max(0., a), max(0., -a),
            not vcg_ok, cosine, angle, gradient)


def _f3_notches(qrs):
    # A local trough needs positive shoulders on both sides, at least
    # 12 ms away. A second R spanning a negative trough scores separately.
    first = np.maximum.accumulate(qrs, axis=1)[:, :-12]
    last = np.maximum.accumulate(qrs[:, ::-1], axis=1)[:, ::-1][:, 12:]
    floor = qrs[:, 6:-6]
    shoulder = np.minimum(first, last)
    depth = np.maximum(0., np.minimum(shoulder, shoulder - floor))
    notch = np.tanh(depth.max(axis=1) / .12)
    rsr = np.tanh(np.maximum(0., np.minimum(shoulder, -floor)).max(axis=1) / .1)
    return notch, rsr


def extra_features(x: np.ndarray) -> np.ndarray:
    """One finite vector. Timing and vector flags distinguish missing from zero."""
    x = np.asarray(x, dtype=np.float64, order="C")
    if x.shape != (12, 5000):
        raise ValueError("Expected a (12, 5000) strip")
    ok, centers, rr = _f3_anchors(x)
    template = None if centers is None else _f3_template(x, ok, centers)
    if template is None:
        out = np.zeros(len(EXTRA_NAMES))
        for name in ("anchor_missing", "pr_missing", "qt_missing", "axis_missing", "vcg_missing"):
            out[F3_GLOBAL.index(name)] = 1.
        out[len(F3_GLOBAL):len(F3_GLOBAL) + 12] = ~ok
        return out

    beat, start, end = template
    pr, qt, t, asym, t_limit = _f3_intervals(beat, start, end, rr, ok.sum())
    qrs = beat[:, start:end]
    duration = qrs.shape[1] * 2
    wide = np.clip((duration - 95) / 35, 0., 1.)
    area = 2 * qrs.sum(axis=1)
    t_end = start + int(qt / 2) if qt else t_limit
    vectors = _f3_vectors(area, 2 * beat[:, end:t_end].sum(axis=1), ok)
    r = np.maximum(0., qrs.max(axis=1))
    delay = qrs.argmax(axis=1) * (2 / 60) * r / (.05 + r)
    terminal = qrs[:, -10:].mean(axis=1)
    notch, rsr = _f3_notches(qrs)

    # Before the first appreciable R, measure a negative deflection as Q.
    # QS complexes retain an early Q and the full negative excursion.
    positive = qrs > np.maximum(.035, .06 * r[:, None])
    first = np.where(positive.any(axis=1), positive.argmax(axis=1), qrs.shape[1])
    idx = np.arange(qrs.shape[1])
    initial = (idx < first[:, None]) & (idx < 35)
    q = np.maximum(0., -qrs.min(axis=1, where=initial, initial=0.))
    q_width = 2 * np.count_nonzero(initial & (qrs < -.025), axis=1)
    q_ratio = q / (.04 + q + r)
    q_score = np.minimum(np.minimum(q / .1, q_width / 30), q_ratio / .2)
    after = (idx >= first[:, None]) | (first[:, None] == qrs.shape[1])
    s = -qrs.min(axis=1, where=after, initial=0.)
    balance = (r - s) / (.05 + r + s)

    st20, st40, st60 = (beat[:, end + k - 3:end + k + 4].mean(axis=1)
                        for k in (10, 20, 30))
    st = (st20 + st60) / 2
    inversion = np.tanh(np.maximum(0., -t) / .1)
    oppose = np.maximum(0., -np.tanh(area / 15) * np.tanh(t / .12))
    lateral = F3_ZONES["lateral"]
    strain = np.mean((np.tanh(r / .7) * inversion * np.tanh(np.maximum(0., -st) / .1))[lateral])
    sok = (s[6] + max(r[10], r[11])) if ok[6] and (ok[10] or ok[11]) else 0.
    corn = (r[4] + s[8]) if ok[4] and ok[8] else 0.
    paired = np.sqrt(s[6] * max(r[10], r[11]))
    loss = np.maximum(0., r[6:10] - r[7:11]) * ok[7:11]
    poor = np.mean((ok / (1 + (r / .3) ** 2))[7:10])
    inferior, high = st[[1, 2, 5]].mean(), st[[0, 4]].mean()
    globals_ = (
        0., centers.size / 10, rr, duration / 100, wide,
        not pr, pr / 200, max(0., (pr - 200) / 60), not qt, qt / 400, qt / (400 * np.cbrt(rr)),
        *vectors, sok / 3, corn / 2, corn * duration / 200, paired,
        strain, strain * max(sok / 3, corn / 2), delay[lateral].mean(), delay[6:8].max(),
        rsr[6:8].max(), wide * max(0., -terminal[lateral].mean()) * max(0., terminal[6:8].max()) / .1,
        wide * notch[lateral].mean(), wide * oppose.mean(), poor, loss.max(),
        max(0., min(inferior, -high)) / .1, max(0., min(high, -inferior)) / .1,
    )
    per_lead = np.stack((
        r, s, balance, area / 40, delay, terminal / .4,
        q / .3, q_width / 40, q_ratio, notch, st20 / .1,
        (st60 - st20) / .1, (st20 - 2 * st40 + st60) / .05,
        t / .25, .1 / (.1 + np.abs(t)), inversion, asym, oppose,
    ), axis=1)
    per_lead[~ok] = 0.
    # The strongest adjacent pair is bounded by its weaker member.
    evidence = np.stack((q_score, q_width / 40, np.maximum(0., st) / .1,
                         np.maximum(0., -st) / .1, inversion), axis=1)
    zones = []
    for leads in F3_ZONES.values():
        local = evidence[leads]
        zones.append(np.minimum(local[:-1], local[1:]).max(axis=0))
    values = [globals_, ~ok, per_lead.ravel(), *zones]
    if INCLUDE_REDUNDANT_VOLTAGES:
        peguero = (s.max() + s[9]) if ok[9] else 0.
        lewis = (r[0] + s[2] - s[0] - r[2]) if ok[0] and ok[2] else 0.
        values.append((peguero / 3, lewis / 2, sok * duration / 300,
                       max(0., sok - 3.5), max(0., corn - 2.5)))
    return np.clip(np.concatenate(values), -6., 6.)
