"""Synthetic checks only. No external ECG, patient or experiment files."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from harness.audit_rules import audit_source, runtime_guard
from policies.seed_v0.training import _calibrate
from policies.transfer import ridge
from scripts import transfer_appendix as transfer


def test_analytic_loo_matches_literal_refits():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(16, 7))
    x[:, -1] = 3.1
    y = rng.integers(2, size=(16, 23))
    y[:, 0] = 0
    y[:, 1] = np.arange(len(x)) == 0
    source = Path(ridge.__file__)
    audit_source(source.read_bytes(), source.name)
    with runtime_guard():
        model, scores, selection = ridge.fit_features(x, y)
        p = ridge.predict_features(model, x)
    design = np.column_stack((np.ones(len(x)), x))
    losses = []
    for penalty in selection["lambdas"]:
        shrink = np.diag([0] + [penalty] * x.shape[1])
        def predict_excluding(i):
            keep = np.arange(len(x)) != i
            d = design[keep]
            return design[i] @ np.linalg.solve(d.T @ d + shrink, d.T @ y[keep])
        ref = np.stack([predict_excluding(i) for i in range(len(x))])
        losses.append(np.square(y - ref).mean())
        if penalty == selection["best_lambda"]:
            np.testing.assert_allclose(scores, ref, atol=2e-12)
    np.testing.assert_allclose(selection["losses"], losses)
    assert selection["best_lambda"] == selection["lambdas"][np.argmin(losses)]
    slope, offset = _calibrate(scores, y.astype(float))
    np.testing.assert_array_equal(slope, model["slope"])
    np.testing.assert_array_equal(offset, model["offset"])
    assert p.shape == y.shape and (p >= 0).all() and (p <= 1).all()
    assert not np.ptp(p[:, :2], axis=0).any()


def test_loo_grid_tie_and_invalid_labels():
    x, y = np.zeros((5, 3)), np.eye(5)
    assert ridge.fit_features(x, y)[2]["best_lambda"] == 1000.0
    with pytest.raises(ValueError, match="binary"):
        ridge.fit_features(x, y + 1)


@pytest.mark.parametrize("split", ["test", "fit/../../dev", None, 9])
def test_unsupported_split_rejected_before_reading(split, monkeypatch):
    monkeypatch.setattr(transfer, "_original", lambda: pytest.fail("unexpected I/O"))
    with pytest.raises(ValueError, match="fit or dev"):
        transfer.load_t_features(split)


def test_records_filtered_before_group_access_and_subclasses_unioned():
    taxonomy = ({"A": "MI", "B": "MI", "C": "NORM"},
                {"A": "AMI", "B": "AMI", "C": "NORM"},
                {"AMI": "MI", "NORM": "NORM"}, ("NORM", "AMI"))
    groups = {"a": (1, 4), "b": (2, 9), "never": (3, 10), "empty": (4, 9)}
    def group(pid, labels):
        return SimpleNamespace(attrs={"ID": pid, "fs": 500, "label": labels})
    h5 = {"a": group(1, [b"A", b"B"]), "b": group(2, ["C", "A"]),
          "empty": group(4, ["PVC"])}
    result, names = transfer._targets(h5, groups, tuple(groups), taxonomy)
    assert result["fit"].tolist() == [[0, 1]]
    assert result["dev"].tolist() == [[1, 1]] and names == ["b"]
    taxonomy[2]["AMI"] = "HYP"
    with pytest.raises(ValueError, match="projection"):
        transfer._targets(h5, groups, tuple(groups), taxonomy)


def test_dev_path_pairing_rejects_wrong_fold_and_wrong_identity(tmp_path):
    database = tmp_path / "ptbxl_database.csv"
    header = "filename_hr,filename_lr,strat_fold\n"
    first = "records500/00000/00001_hr,records100/00000/00001_lr,9\n"
    other = "records500/00000/00002_hr,records100/00000/00002_lr,10\n"
    database.write_text(header + first + other, encoding="utf-8")
    assert transfer._dev_paths(database, ["00001_hr"]) == [tmp_path / "records100/00000/00001_lr"]
    with pytest.raises(ValueError, match="Missing"):
        transfer._dev_paths(database, ["00002_hr"])
    database.write_text(header + first.replace("00001_lr", "00002_lr"), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        transfer._dev_paths(database, ["00001_hr"])


def test_rate_adapter_and_guarded_header():
    t = np.arange(1000)[:, None] / 100
    wave = np.sin(t * np.arange(1, 13))
    out = transfer._upsample(wave)
    assert out.dtype == np.float32 and out.shape == (12, 5000) and out.flags.c_contiguous
    np.testing.assert_array_equal(out, resample_poly(wave, 5, 1, axis=0, padtype="line").T.astype("f"))
    for invalid in (wave.T, wave[:, :-1], np.full_like(wave, np.nan), wave.astype(int)):
        with pytest.raises(ValueError, match="100 Hz"):
            transfer._upsample(invalid)
    fields = dict(record_name="r", file_name=["r.dat"] * 12, fs=100, sig_len=1000,
                  n_sig=12, units=["mV"] * 12, sig_name=list(transfer.vault.LEAD_NAMES))
    transfer._validate_header(SimpleNamespace(**fields), "r")
    for key, wrong in (("fs", 500), ("units", ["V"] * 12), ("sig_len", 999), ("n_sig", 11),
                       ("sig_name", fields["sig_name"][::-1]), ("record_name", "other"),
                       ("file_name", ["other.dat"] * 12)):
        with pytest.raises(ValueError, match="WFDB"):
            transfer._validate_header(SimpleNamespace(**{**fields, key: wrong}), "r")


def test_t_observations_replay_and_integrity(tmp_path, monkeypatch):
    rng = np.random.default_rng(22)
    x = rng.normal(size=(6, 4))
    y = np.tile(np.eye(5, dtype=int), (2, 1))[:6]
    weights = dict(coef=rng.normal(size=(4, 5)), bias=np.zeros(5), slope=np.ones(5),
                   offset=np.zeros(5))
    probs = np.stack([transfer.expit(row @ weights["coef"]) for row in x])
    order = {k: transfer._check_labels(y, len(y)) for k in ("fit", "dev")}
    original = (SimpleNamespace(p=probs, y=y, report={"label_order_sha256": order}),
                None, weights, x.mean(axis=0), x.std(axis=0))
    monkeypatch.setattr(transfer, "CACHE", tmp_path)
    monkeypatch.setattr(transfer, "WIDTH", 4)
    monkeypatch.setattr(transfer, "SPLITS", {"fit": 6, "dev": 6})
    info = {"T": transfer.IDENTITY}
    for split in ("fit", "dev"):
        info[split] = transfer._verify_matrix(split, x, y, original)
        np.save(tmp_path / f"{split}.npy", x)
        np.save(tmp_path / f"{split}_y.npy", y)
    manifest = tmp_path / "t_features.json"
    manifest.write_text(transfer.json.dumps(info), encoding="utf-8")
    for split in ("fit", "dev"):
        read_x, read_y = transfer._read_features(split, original)
        assert not read_x.flags.writeable and not read_y.flags.writeable
        del read_x, read_y
        with pytest.raises(ValueError, match="mismatch"):
            transfer._verify_matrix(split, x + 1, y, original)
    # Equal column moments and identical class labels alone cannot detect this swap.
    x[[0, 5]] = x[[5, 0]]
    np.save(tmp_path / "fit.npy", x)
    with pytest.raises(ValueError, match="integrity"):
        transfer._read_features("fit", original)


def test_rate_pairing_uses_original_thresholds_and_direction(monkeypatch):
    y = np.tile(np.eye(5, dtype=int), (4, 1))
    baseline = y * 0.8 + 0.1
    challenge = baseline.copy()
    challenge[0, 0] = 0.25
    t = np.full(5, 0.25)  # strict comparison makes the first decision a loss
    registered = SimpleNamespace(y=y, p=baseline, thresholds=t, report={"metrics": {}})
    monkeypatch.setattr(transfer.metrics, "tune_thresholds_f1", lambda *a: pytest.fail("retuned"))
    pair = transfer.metrics.paired_bootstrap
    def check_alignment(truth, a, b, ta, tb, *, n_bootstrap, boot_seed):
        assert ta is tb is t and a is challenge and b is baseline
        assert n_bootstrap == 1000 and boot_seed == 2026
        return pair(truth, a, b, ta, tb, n_bootstrap=2, boot_seed=boot_seed)
    monkeypatch.setattr(transfer.metrics, "paired_bootstrap", check_alignment)
    output = transfer._rate_report(registered, challenge, "dummy")
    change = output["changes_from_500hz"]["tuned"]["NORM"]
    assert change["wins"] == 0 and change["losses"] == 1
    assert output["paired_100_minus_500"]["metrics"]["f1_macro_at_val_tuned"]["delta"] < 0


def test_quality_detects_lag_and_gain_without_modifying_inputs():
    rng = np.random.default_rng(113)
    high = rng.normal(size=(12, 5000))
    reference = high.copy()
    for lag in range(-2, 3):
        low = np.roll(high[:, ::5], lag, axis=1).T * 2 + np.arange(12)
        initial = low.copy()
        corr, ratio, best = transfer._pair_quality(high, low)
        assert best == lag and ratio == pytest.approx(2)
        assert (corr > 0.99) == (lag == 0)
        np.testing.assert_array_equal(low, initial)
        np.testing.assert_array_equal(high, reference)
