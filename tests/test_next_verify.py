import json

import numpy as np

from scripts.next_hl.nested import models
from scripts.next_hl.split import PUBLIC
from scripts.next_hl.verify import pair_residual, ridge_residual


def test_normal_equation_replay_detects_bad_objective_and_heads():
    rng = np.random.default_rng(617)
    x = rng.normal(size=(203, 16))
    z = rng.normal(size=(203, 7))
    z[:, -1] = 2.6
    y = rng.integers(0, 2, (203, 5))
    heads = models(x, y, {"D": z}, True)
    w = heads["D"][3][0]
    assert ridge_residual(x, z, y, w, 10., 10.) < 1e-10
    assert ridge_residual(x, z, y, w, 10., 1.) > 1e-5
    for key in ("E", "F"):
        w = heads[key][1][0]
        assert pair_residual(x, y, w, 10., key == "E") < 1e-10
        assert pair_residual(x, y, w, 10., key != "E") > 1e-5


def test_public_outer_replay_has_full_coverage():
    replay = json.loads((PUBLIC / "replay.json").read_bytes())
    assert (replay["arms"], replay["outer_heads"], replay["held_out_records"]) == (22, 110, 17072)
    assert replay["prediction_hashes_match"] and replay["selection_and_calibration_match"]
    assert max(replay["max_abs_error"].values()) < 1e-7
