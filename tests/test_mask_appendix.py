"""Synthetic-only checks for the fit/dev interval-mask appendix."""

from dataclasses import replace
from hashlib import sha256

import h5py
import numpy as np
import pytest

from policies.track_b import beat_aligned as masks
from scripts import mask_appendix as app


def test_offset_windows_and_cursor():
    assert masks.intervals([100, 300, 330], [140, 330, 380], [160, 325, 680]) == (
        [(100, 140), (330, 380)], [(140, 160), (380, 680)])
    assert masks.intervals([500, 0], [120, 300, 621], [420, 500, 640, 641]) == (
        [(0, 120)], [(120, 420), (621, 641)])
    # Unpaired offsets may have a tail even with no QRS detection.
    assert masks.intervals(None, [100, 110, 120], [120, 150]) == ([], [(100, 120), (120, 150)])
    assert masks.intervals([4999], [5000], [5000]) == ([(4999, 5000)], [])


@pytest.mark.integration
def test_reference_parity_on_irregular_synthetic_landmarks():
    if not app.REFERENCE.is_file():
        pytest.skip("Optional MyCAD source unavailable")
    reference = app._oracle()
    rng = np.random.default_rng(2026)
    for _ in range(20):
        row = {lead: tuple([None, np.nan, np.inf, -1, 5001, 5000, 15.1, 15.2,
                            *rng.integers(0, 5000, rng.integers(0, 100))]
                           for _ in range(3)) for lead in app.vault.LEAD_NAMES}
        actual, _ = masks.render(row)
        np.testing.assert_array_equal(actual, reference(row))
        assert not (actual[:12] & actual[12:]).any()


@pytest.mark.parametrize("split", [10, "test", "TEST", None, np.str_("fit"), "../dev"])
def test_split_guard_before_io(monkeypatch, split):
    monkeypatch.setattr(app.vault, "_check_version", lambda _: pytest.fail("Access before guard"))
    with pytest.raises(PermissionError):
        next(app._records(split))
    with pytest.raises(PermissionError):
        app._mask_data(split)


def test_reader_ignores_closed_groups_and_empty_labels(tmp_path, monkeypatch):
    path, db, scp = (tmp_path / name for name in ("fixture.h5", "db.csv", "scp.csv"))
    scp.write_text(",diagnostic,diagnostic_class\nN,1,NORM\nM,1,MI\n", encoding="utf-8")
    group_hash, rows = sha256(), []
    with h5py.File(path, "w", track_order=True) as h5:
        for i, fold, label in ((4, 8, "N"), (5, 10, "M"), (1, 1, "M"), (2, 1, "?"), (3, 9, "N")):
            name = f"{i:05d}_hr"
            rows.append(f"{i},{i},{fold},directory/{name}\n")
            group_hash.update(f"{name},{i},{i},{fold}\n".encode())
            g = h5.create_group(name)
            g.attrs.update(ID=i, fs=500, label=label)
            if fold == 10 or label == "?":
                continue
            kp = g.create_group("keypoints")
            for lead in app.vault.LEAD_NAMES:
                a = kp.create_group(lead)
                for field, base in (("QRS_on", 100), ("QRS_off", 150), ("T_off", 300)):
                    a[field] = [base + i]
    db.write_text("ecg_id,patient_id,strat_fold,filename_hr\n" + "".join(reversed(rows)),
                  encoding="utf-8")
    assets = replace(app.vault._ASSETS, h5=path, database=db, scp=scp,
                     h5_version=(path.stat().st_size, path.stat().st_mtime_ns),
                     groups_digest=group_hash.hexdigest(), scp_digest=sha256(scp.read_bytes()).hexdigest())
    monkeypatch.setattr(app.vault, "_ASSETS", assets)
    get = h5py.Group.__getitem__

    def checked(group, key):
        assert key != "00005_hr" and key != "ecg"
        return get(group, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", checked)
    rows = list(app._records("fit"))
    assert [row["I"][0][0] for row, _ in rows] == [104, 101]
    assert [y[:2] for _, y in rows] == [(1, 0), (0, 1)]
    assert [row["V6"][0][0] for row, _ in app._records("dev")] == [103]


def test_single_and_block_grid_against_explicit_leave_one_out():
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(18, 7))
    x[:, 1] = x[:, 0]  # collinearity is expected in the interval features
    y = rng.integers(2, size=(18, 5))
    for width in (0, 3):
        runs = app.ridge.fit_heads(x, y, ecg_width=width)
        assert set(runs) == ({"B1"} if not width else {"B2", "B2_block"})
        for name, (head, loo, choice) in runs.items():
            grid = choice["grid"]
            assert len(grid) == (15 if name == "B2_block" else 5)
            assert choice["chosen_index"] == min(range(len(grid)), key=lambda i: grid[i]["mse"])
            design = np.column_stack((np.ones(len(x)), x))
            for i, args in enumerate(grid):
                d = np.full(x.shape[1], args["penalty"])
                d[width:] *= args["ratio"]
                penalty = np.diag(np.r_[0., d])
                expected = np.empty_like(y, dtype=float)
                for j, row in enumerate(design):
                    keep = np.arange(len(x)) != j
                    z = design[keep]
                    expected[j] = row @ np.linalg.solve(z.T @ z + penalty, z.T @ y[keep])
                assert args["mse"] == pytest.approx(np.square(y - expected).mean(), abs=1e-12)
                if i == choice["chosen_index"]:
                    np.testing.assert_allclose(loo, expected, atol=1e-12, rtol=1e-12)
                    full = np.linalg.solve(design.T @ design + penalty, design.T @ y)
                    np.testing.assert_allclose(np.vstack((head.bias, head.coef)), full, atol=1e-12)


def test_grid_ties_and_incompatible_inputs():
    x, y = np.ones((8, 6)), np.ones((8, 5))
    for _, (head, _, choice) in app.ridge.fit_heads(x, y, ecg_width=3).items():
        assert choice["chosen_index"] == len(choice["grid"]) - 1
        np.testing.assert_allclose(head.probabilities(x), 8.5 / 9.)
    for bad in (-1, 6, True):
        with pytest.raises(ValueError):
            app.ridge.fit_heads(x, y, ecg_width=bad)
    with pytest.raises(ValueError):
        app.ridge.fit_heads(x, y[:, 1:])
    with pytest.raises(ValueError):
        app.ridge.fit_heads(x * np.nan, y)


def test_single_record_24_and_36_channel_predictions():
    points = {lead: ([300], [350], [500]) for lead in app.vault.LEAD_NAMES}
    mask = masks.render(points)[0]
    z = app.mask_features.features(mask)
    ecg = np.arange(60000, dtype=float).reshape(12, 5000)
    assert len(z) == 533
    for width in (0, 1895):
        rng = np.random.default_rng(width)
        head = app.ridge.Head(rng.normal(size=(width + len(z), 5)) * .01, np.zeros(5),
                              np.ones(5), np.zeros(5))
        if width:
            strip = np.vstack((ecg, mask))

            def observe(x):
                np.testing.assert_array_equal(x, ecg)
                return np.arange(width) / width

            p = head.predict_proba(strip, observe)
            np.testing.assert_array_equal(p, head.probabilities(np.r_[observe(ecg), z]))
            with pytest.raises(ValueError):
                head.predict_proba(strip)
        else:
            np.testing.assert_array_equal(head.predict_proba(mask), head.probabilities(z))
            with pytest.raises(ValueError):
                head.predict_proba(np.vstack((ecg, mask)))


def test_pair_counts_and_mask_audit_fail_closed():
    points = {lead: ([300], [350], [500]) for lead in app.vault.LEAD_NAMES}
    with pytest.raises(ValueError, match="disagreement"):
        app._audit_row(points, lambda *a, **kw: np.zeros((24, 5000)), {})
    y = np.array([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]]).T
    a = np.ones_like(y) * .5
    b = np.ones_like(y) * .6
    changes = app._pair_counts(y, (a, .4), (b, .7))
    for label in app.SUPERCLASS_NAMES:
        for mode in ("tuned", "fixed_05"):
            assert changes[mode][label] == {
                "wins": 1, "losses": 1, "both_wrong": 0, "both_correct_count": 0}


def test_cache_and_ecg_join_reject_corruption(tmp_path, monkeypatch):
    n = 2
    y = np.eye(5, dtype=np.uint8)[:n]
    x = np.zeros((n, 533))
    monkeypatch.setattr(app, "CACHE", tmp_path)
    monkeypatch.setattr(app, "SPLITS", {"fit": (n, sha256(y).hexdigest())})
    monkeypatch.setattr(app, "_oracle", lambda: None)
    monkeypatch.setattr(app, "_extract", lambda *args: (x, y, {"checked_records": n}))
    _, target, audit = app._mask_data("fit")
    with pytest.raises(ValueError, match="splits"):
        app._check_observations("fit", target[::-1], np.zeros((n, 1895)), y)
    x[0, 0] = 1
    np.savez(tmp_path / "fit.npz", features=x, labels=y, audit=app.json.dumps(audit))
    with pytest.raises(ValueError, match="cache"):
        app._mask_data("fit")
