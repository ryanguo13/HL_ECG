"""Registered V observations, computed in memory from locked P partitions."""

import numpy as np

from harness.audit_rules import audit_source
from policies.candidates.next_p.features import _p_power
from policies.candidates.next_v.features import _v_blocks
from scripts.build_candidate import _once
from . import occupancy_design, p_shards
from .split import ROOT

WIDTHS = dict(V=816, Vshift=816, Vraw=816, Vcat=816, Vdup=816, Vfull=408, VnoR=792, VnoD=432)
NAMES = tuple(WIDTHS)
FRAGMENT = ROOT / "policies/candidates/next_v/features.py"


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered enrichment arm")
    return WIDTHS[name]


def source(name):
    size = width(name)
    text = occupancy_design.source("P").decode("utf-8")
    text = _once(text, 'extra = _p_features("P", x, patches, codes, dictionary)',
                 f'extra = _v_features("{name}", x, patches, dictionary)')
    text = _once(text, 'FEATURE_NAMES += tuple("P." + str(i) for i in range(408))',
                 f'FEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))')
    code = (text + "\n" + FRAGMENT.read_text(encoding="utf-8")).encode("utf-8")
    audit_source(code, "inference.py")
    return code


def encode(strips):
    n, ticks = len(strips.ids), strips.ticks
    result = {k: np.empty((n, width(k))) for k in NAMES}
    for start in range(0, n, 512):
        sl = slice(start, start + 512)
        rows = _v_blocks(NAMES, strips.Q[sl], strips.S[sl], ticks[sl], strips.prior, _p_power)
        for k, target in result.items():
            x = rows[k]
            if x.dtype != np.float64 or x.shape != target[sl].shape or not np.isfinite(x).all():
                raise ValueError("Invalid enrichment observations for " + k)
            target[sl] = x
    return result


def load(held, fold):
    return encode(p_shards.read(held, fold))
