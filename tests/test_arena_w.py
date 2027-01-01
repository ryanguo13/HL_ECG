"""Synthetic prefix, interaction, and unmodified pruning control for W."""

import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from scripts.build_candidate import sources as family_sources
from scripts.build_round import build, sources


def test_interaction_on_wide_discordant_strip_and_missing_beat():
    # Opposing V1 and lateral complexes plus a T deflection of reversed sign.
    t = (np.arange(5000) * 2 + 500) % 1000 - 500
    lead = np.ones((12, 1))
    lead[6:8] *= -1
    strip = lead * (np.exp(-.5 * (t / 22) ** 2) - .25 * np.exp(-.5 * ((t - 270) / 45) ** 2))
    x = np.stack((strip, np.zeros_like(strip)))
    x.flags.writeable = False
    assert sources("W", True) == family_sources("F3")
    with _modules(_compile("inference.py", sources("W", True)[0])) as parent:
        baseline = parent.inference.features_batch(x)
        names = parent.inference.FEATURE_NAMES
    with _modules(_compile("inference.py", sources("W")[0])) as package:
        mod = package.inference
        assert mod.FEATURE_NAMES == names + ("w.discordance_x_paired_mv",)
        z = mod.features_batch(x)
        np.testing.assert_array_equal(mod.features(x[0]), z[0])
    assert z.shape == (2, 584)
    np.testing.assert_array_equal(z[:, :-1], baseline)
    np.testing.assert_array_equal(z[:, -1], baseline[:, names.index("f3.wide_discordance")]
                                  * baseline[:, names.index("f3.paired_mv")])
    assert z[0, -1] > 0 and z[1, -1] == 0


def test_build_exclusive_and_reject_unknown(tmp_path):
    with pytest.raises(ValueError):
        sources("../F3")
    dest = build("W", root=tmp_path)
    assert sorted(p.name for p in dest.iterdir()) == ["inference.py", "training.py"]
    with pytest.raises(FileExistsError):
        build("W", root=tmp_path)
