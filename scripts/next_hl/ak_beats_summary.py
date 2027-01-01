"""Aggregate AK beat diagnostics. All data-dependent cutoffs use outer training rows."""

import numpy as np

from . import observe
from .ak_beats import ROWS, TOL
from .c_cube import publish
from .split import FOLDS


TIMING = ("level", "translation", "stretch", "time", "match", "wrong",
          "mv_level", "mv_translation", "mv_stretch", "mv_time", "mv_match", "mv_wrong",
          "clip_time", "clip_broken_time", "trim_time", "trim_match", "trim_wrong")
REPEAT = tuple(f"{part}_{key}" for part in ("odd", "half")
               for key in ("h", "delta", "shift", "diag", "scatter", "broken"))
BLOCK = ("amp", "start_sd", "end_sd", "width_sd", "mid_sd", "width",
         "top", "limited_top", "trim_delta", "delta2", *TIMING, *REPEAT)
SMALL = ("amp", "mid_sd", "width_sd", "top", "time", "match", "wrong", "mv_time",
         "mv_match", "mv_wrong", "clip_time", "clip_broken_time", "odd_h", "odd_delta",
         "odd_shift", "half_h", "half_delta", "half_shift")


def _measure(x):
    v = x[np.isfinite(x)]
    if not len(v):
        return [0, None, None, None]
    return [len(v), float(v.mean()), *np.quantile(v, [.5, .9]).tolist()]


def _cuts(x, fold, eligible, percentiles=(.25, .5, .75)):
    train = eligible & np.isfinite(x)
    bounds = np.array([np.quantile(x[train & (fold != i)], percentiles) for i in FOLDS])
    cell = (x[:, None] > bounds[fold]).sum(axis=1)
    cell[~train] = -1
    return cell, bounds.tolist()


def _group(x, mask, keys):
    return dict(n=int(mask.sum()), **{key: _measure(x[key][mask]) for key in keys})


def summarize(data, error, y, fold):
    beats = data["beats"]
    good = beats >= 5
    if (not 0 <= error < TOL or not np.array_equal(fold, data["fold"]) or len(fold) != 17072
            or np.sum(good) != 17033 or int(beats.sum()) != 195714 or np.sum(beats > 0) != 17054):
        raise ValueError("Unexpected grouped-fit AK diagnostics")
    if not np.array_equal(data["Q_end_sd"], data["R_start_sd"], equal_nan=True):
        # The two timestamps are separated by exactly 11 samples. Only roundoff can differ.
        np.testing.assert_allclose(data["Q_end_sd"], data["R_start_sd"], rtol=0, atol=1e-12)
    shared = ("beats", "detected", "bpm", "drift", "offset", "noise")
    out = dict(split="fit", records=len(fold), beats=int(beats.sum()), max_error=float(error),
               supported=int((beats > 0).sum()), repeat=int((beats >= 10).sum()),
               common=_group(data, good, shared), blocks={})
    for key in "QR":
        x = {k: data[key+"_"+k] for k in BLOCK}
        x.update({k: data[k] for k in shared})
        cuts, cells = {}, {}
        for name in ("amp", "drift", "offset", "noise", "bpm", "mid_sd"):
            cells[name], cuts[name] = _cuts(x[name], fold, good)
        stable = ((beats >= 10) & (x["top"] <= .5) & (cells["drift"] <= 1)
                  & (cells["noise"] <= 1) & (x["bpm"] >= 60) & (x["bpm"] <= 90))
        labels = y.astype(bool)
        groups = dict(eligible=good, repeat=beats >= 10, short=good & (beats < 10),
                      trim=beats >= 6, stable=stable, dominant=good & (x["top"] > .5),
                      other=good & (x["top"] <= .5),
                      HYP_CD=good & labels[:, 4] & labels[:, 3] & ~labels[:, 2] & ~labels[:, 1],
                      STTC_MI=good & labels[:, 2] & labels[:, 1])
        stats = {name: _group(x, mask, BLOCK) for name, mask in groups.items()}
        for name, cell in cells.items():
            for j in range(4):
                stats[f"{name}_{j}"] = _group(x, cell == j, SMALL)
        for j in range(4):
            stats[f"stable_amp_{j}"] = _group(x, stable & (cells["amp"] == j), SMALL)
        stats["folds"] = [_group(x, good & (fold == i), BLOCK) for i in FOLDS]
        stats["cuts"] = cuts
        stats["fixed_mid_and_width"] = int((good & (x["mid_sd"] == 0) & (x["width_sd"] == 0)).sum())
        stats["fixed_width"] = int((good & (x["width_sd"] == 0)).sum())
        out["blocks"][key] = stats
    return out


def run():
    y, fold = observe.index()
    with np.load(ROWS, allow_pickle=False) as saved:
        data = {k: saved[k] for k in saved.files if k != "max_error"}
        error = float(saved["max_error"])
    publish("ak_beats", summarize(data, error, y, fold))


if __name__ == "__main__":
    run()
