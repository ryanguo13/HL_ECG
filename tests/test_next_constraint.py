"""Output masks, preregistered decisions and new-partition wiring, synthetic only."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import constraint as c


@pytest.mark.parametrize("name,allowed,strong", [
    ("J", "24", ""), ("Jswap", "13", ""), ("Jall", "01234", ""), ("Jnone", "", ""),
    ("K", "24", "24"), ("Kswap", "13", "24"), ("Kall", "01234", "24"),
    ("Knone", "", "24"), ("Kmis", "24", "13"), ("Kpruned", "24", "24"),
])
def test_registered_constraints(name, allowed, strong):
    mask, d = c.specification(name)
    assert mask.shape == (495 if name.endswith("pruned") else 639, 5)
    assert mask[:351].all()
    for j in range(5):
        assert np.all(mask[351:, j] == (str(j) in allowed))
        assert d[j] == (10 if str(j) in strong else 1)


def _example():
    def row(i):
        return dict(auroc=.92 + .001*i, delta=.001*i, positive_folds=4,
                    by_class={k: i*.001 for k in c.SUPERCLASS_NAMES},
                    groups={g: dict(rate=.15 - .001*i) for g in c.GROUPS})
    return {k: row(0 if k == "T" else 3 if k == "K" else 2 if k == "J" else 1)
            for k in ("T", *c.NAMES)}


@pytest.mark.parametrize("name", c.CANDIDATES)
def test_common_gate(name):
    d = _example()
    assert c.gate(d, name)["pass_fit"]
    for key, value in [("delta", .0009999), ("positive_folds", 3)]:
        assert not c.gate({**d, name: dict(d[name], **{key: value})}, name)["pass_fit"]
    for cls, v in [("MI", 0.), ("STTC", 0.), ("CD", -.002001)]:
        bad = _example()
        bad[name]["by_class"][cls] = v
        assert not c.gate(bad, name)["pass_fit"]
    for group in ("MI_only", "STTC_MI"):
        for rate in (None, .15):
            bad = _example()
            bad[name]["groups"][group]["rate"] = rate
            assert not c.gate(bad, name)["pass_fit"]


def test_controls_and_mechanism():
    d = _example()
    with pytest.raises(ValueError):
        c.gate(d, "Kall")
    with pytest.raises(ValueError):
        c.specification("Jswappruned")
    for k in ("Jall", "Jnone", "Jswap", "J", "Knone", "Kmis", "Kswap"):
        name = "K" if k in ("J", "Knone", "Kmis", "Kswap") else "J"
        assert not c.gate({**d, k: d[name]}, name)["pass_fit"]
    d["Kall"] = dict(d["K"], auroc=.99)
    assert c.gate(d, "K")["pass_fit"]
    d["K"]["by_class"]["HYP"] = 0.
    assert not c.gate(d, "K")["pass_fit"]
    d["Jall"]["groups"]["MI_only"]["rate"] = d["J"]["groups"]["MI_only"]["rate"]
    assert not c.gate(d, "J")["pass_fit"]


def test_partition_scores_train_only_and_no_grid_mixing(tmp_path, monkeypatch):
    rng = np.random.default_rng(203)
    fold = np.repeat(np.arange(5), 7)
    x, z = rng.normal(size=(35, 6)), rng.normal(size=(35, 639))
    y = rng.integers(2, size=(35, 5))
    monkeypatch.setattr(c.nested, "GRID", tmp_path)
    monkeypatch.setattr(c.nested, "t_matrix", lambda held, labels: x)
    with threadpool_limits(1):
        c.partition((2,), y, fold, z, ("K",))
        with np.load(tmp_path / "K/2.npz") as f:
            old = f["v2"]
            for w, b, scores in zip(f["coef"], f["bias"], old, strict=True):
                assert not w[6 + 351:, [0, 1, 3]].any()
                np.testing.assert_allclose(np.column_stack((x, z))[fold == 2] @ w + b, scores, atol=1e-11)
        y[fold == 2] = 1 - y[fold == 2]
        c.partition((2,), y, fold, z, ("K",))
        with np.load(tmp_path / "K/2.npz") as f:
            np.testing.assert_array_equal(old, f["v2"])
        c.partition((1, 2), y, fold, z, ("K",))
        with np.load(tmp_path / "K/12.npz") as f:
            assert set(f.files) == {"v1", "v2"} and f["v1"].shape == (6, 7, 5)
