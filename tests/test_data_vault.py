"""Tiny synthetic assets exercise the seal. Real integration is fit/dev only."""

from dataclasses import replace
from hashlib import sha256
import json

import h5py
import numpy as np
import pandas as pd
import pytest

from harness import data_vault as vault
from harness import seal


def _version(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@pytest.fixture
def assets(tmp_path, monkeypatch):
    # Deliberately distinct HDF5 creation order, lexical order and CSV order.
    records = [
        (4, 44, 8, ["M", "S", "M"]),
        (3, 33, 9, ["C", "H"]),
        (1, 11, 1, ["N"]),
        (5, 55, 10, ["M"]),
        (2, 22, 1, ["Z"]),
        (6, 66, 10, ["Z"]),
    ]
    h5 = tmp_path / "synthetic.h5"
    database = tmp_path / "ptbxl_database.csv"
    scp = tmp_path / "scp_statements.csv"
    audit = tmp_path / "audit.json"
    scp.write_text(
        ",diagnostic,diagnostic_class\nN,1.0,NORM\nM,1,MI\nS,1,STTC\nC,1,CD\nH,1,HYP\nZ,,MI\n",
        encoding="utf-8",
    )
    digest = sha256()
    rows = []
    with h5py.File(h5, "w", track_order=True) as handle:
        for idx, pid, fold, labels in records:
            name = f"{idx:05d}_hr"
            digest.update(f"{name},{idx},{pid},{fold}\n".encode())
            rows.append(f"{idx},{pid}.0,{fold},records500/00000/{name},unused,unused\n")
            group = handle.create_group(name)
            group.attrs["ID"] = f"{pid}.0"
            group.attrs["fs"] = 500
            group.attrs["label"] = np.asarray(labels, dtype="S2")
            group.create_dataset("ecg", data=np.full((12, 5000), idx, dtype=np.float64))
            group["keypoints"] = h5py.SoftLink("/must-not-be-opened")
    database.write_text(
        "ecg_id,patient_id,strat_fold,filename_hr,report,scp_codes\n" + "".join(reversed(rows)),
        encoding="utf-8",
    )
    audit.write_text(json.dumps({
        "h5_path": str(h5),
        "total_records": len(records),
        "split_verification": {
            "ptbxl_strat_fold": {
                "counts": {"train": 2, "val": 1, "test": 1},
                "patient_overlap_counts": {"train_val": 0, "train_test": 0, "val_test": 0},
            },
            "stratified_seed42": {"counts": {"train": 1, "val": 1, "test": 2}},
        },
    }), encoding="utf-8")
    fixture = vault._Assets(
        h5, database, scp, audit, _version(h5), digest.hexdigest(),
        sha256(scp.read_bytes()).hexdigest(), (2, 1, 1),
    )
    monkeypatch.setattr(vault, "_ASSETS", fixture)
    monkeypatch.setattr(seal, "SELECTED", tmp_path / "selected")
    return fixture


def _fake_deployment(assets):
    # Only ever called with the synthetic fixture and a temporary claim directory.
    assert seal.SELECTED == assets.h5.parent / "selected"
    (seal.SELECTED / "choice").mkdir(parents=True)
    lines = []
    for name in seal.PAYLOAD:
        content = name.encode()
        (seal.SELECTED / name).write_bytes(content)
        lines.append(f"{sha256(content).hexdigest()}  {name}\n")
    (seal.SELECTED / "seal.sha256").write_bytes("".join(lines).encode())


def _guard_h5(monkeypatch, closed_names, *, allow_synthetic_claim=False):
    original = h5py.Group.__getitem__

    def checked(group, key):
        if group.name == "/":
            if key in closed_names:
                assert allow_synthetic_claim and (seal.SELECTED / "fold10.claim").exists()
        else:
            assert key == "ecg", "Track A may open only the ECG dataset"
        return original(group, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", checked)


def test_split_order_labels_shape_and_read_only_batches(assets, monkeypatch):
    _guard_h5(monkeypatch, {"00005_hr", "00006_hr"})
    data = vault.DataVault()
    assert data.counts == {"fit": 2, "dev": 1, "test": 1}
    with pytest.raises(TypeError):
        data.counts["fit"] = 3
    x, y = data.load("fit")
    assert x.shape == (2, 12, 5000) and x.dtype == np.float32
    assert y.shape == (2, 5) and y.dtype == np.int64
    np.testing.assert_array_equal(x[:, 0, 0], [4, 1])
    np.testing.assert_array_equal(y, [[0, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    for a in (x, y):
        with pytest.raises(ValueError):
            a.flags.writeable = True
        with pytest.raises(ValueError):
            a.base.flags.writeable = True
        assert isinstance(a.base.base, bytes)
    parts = list(data.iter_batches("fit", batch_size=1))
    assert len(parts) == 2 and not np.shares_memory(parts[0][0], parts[1][0])
    np.testing.assert_array_equal(np.concatenate([p[0] for p in parts]), x)
    dev, labels = data.load("dev")
    np.testing.assert_array_equal(dev, 3.0)
    np.testing.assert_array_equal(labels, [[0, 0, 0, 1, 1]])
    assert _version(assets.h5) == assets.h5_version


def test_no_arbitrary_index_or_implicit_test_read(assets, monkeypatch):
    _guard_h5(monkeypatch, {"00005_hr", "00006_hr"})
    data = vault.DataVault()
    for split in (10, None, "TEST", "fit/../test", ["fit"], np.str_("fit"), slice(None)):
        with pytest.raises(ValueError):
            data.load(split)
    for size in (-1, 0, 1.5, True):
        with pytest.raises(ValueError):
            data.iter_batches("fit", size)
    for method in (data.load, data.iter_batches):
        with pytest.raises(PermissionError):
            method("test")
    with pytest.raises(PermissionError):
        data.load_test_once()
    assert not seal.SELECTED.exists()


def test_claim_precedes_test_access_and_is_not_per_instance(assets, monkeypatch):
    _guard_h5(monkeypatch, {"00005_hr", "00006_hr"}, allow_synthetic_claim=True)
    _fake_deployment(assets)
    data = vault.DataVault()
    with pytest.raises(PermissionError):
        data.load("test")
    with pytest.raises(PermissionError, match="digest"):
        data.load_test_once(expected_digest="different")
    assert not (seal.SELECTED / "fold10.claim").exists()
    x, y = data.load_test_once(expected_digest=seal.require_seal())
    np.testing.assert_array_equal(x, 5.0)
    np.testing.assert_array_equal(y, [[0, 1, 0, 0, 0]])
    with pytest.raises(PermissionError, match="claimed"):
        vault.DataVault().load_test_once()


def test_post_claim_recount_rejects_bad_test_audit_and_burns_claim(assets, monkeypatch):
    with h5py.File(assets.h5, "r+") as h5:
        h5["00006_hr"].attrs["label"] = "N"
    monkeypatch.setattr(vault, "_ASSETS", replace(assets, h5_version=_version(assets.h5)))
    _fake_deployment(assets)
    data = vault.DataVault()
    with pytest.raises(ValueError, match="Fold 10 count"):
        data.load_test_once()
    with pytest.raises(PermissionError, match="claimed"):
        data.load_test_once()


@pytest.mark.parametrize(("old", "new", "message"), [
    ("22.0,1,", "33.0,1,", "overlap"),  # excluded by the empty-label filter
    ("55.0,10,", "11.0,10,", "overlap"),
    ("55.0,10,", "55.0,1,", "projection"),  # cannot relabel a sealed record
    ("33.0,9,", "33.0,0,", "Invalid"),
    ("00004_hr", "00007_hr", "Invalid"),
])
def test_verify_grouping_before_opening_records(assets, old, new, message, monkeypatch):
    _guard_h5(monkeypatch, {f"{i:05d}_hr" for i in range(1, 7)})
    csv = assets.database
    csv.write_text(csv.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        vault.DataVault()


@pytest.mark.parametrize(("field", "value", "message"), [
    ("ID", "99", "patient IDs"), ("fs", 100, "500 Hz"), ("label", "Z", "counts"),
])
def test_fit_metadata_checks(assets, monkeypatch, field, value, message):
    with h5py.File(assets.h5, "r+") as h5:
        h5["00001_hr"].attrs[field] = value
    monkeypatch.setattr(vault, "_ASSETS", replace(assets, h5_version=_version(assets.h5)))
    with pytest.raises(ValueError, match=message):
        vault.DataVault()


@pytest.mark.parametrize(("shape", "value", "message"), [
    ((12, 4999), 0.0, "floating-point"), ((12, 5000), np.nan, "Non-finite"),
])
def test_reject_malformed_waveforms(assets, monkeypatch, shape, value, message):
    with h5py.File(assets.h5, "r+") as h5:
        del h5["00001_hr"]["ecg"]
        h5["00001_hr"].create_dataset("ecg", data=np.full(shape, value))
    monkeypatch.setattr(vault, "_ASSETS", replace(assets, h5_version=_version(assets.h5)))
    with pytest.raises(ValueError, match=message):
        vault.DataVault().load("fit")


def test_audit_counts_and_asset_identity_are_checked(assets):
    data = vault.DataVault()
    report = json.loads(assets.audit.read_text(encoding="utf-8"))
    report["split_verification"]["ptbxl_strat_fold"]["counts"]["test"] = 2
    assets.audit.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="counts"):
        vault.DataVault()
    with h5py.File(assets.h5, "r+") as h5:
        h5.attrs["new_source"] = "different"
    with pytest.raises(ValueError, match="version"):
        data.load("fit")


@pytest.mark.integration
def test_local_track_a_grouping_and_open_splits_only(monkeypatch):
    assets = vault._ASSETS
    if not all(p.is_file() for p in (assets.h5, assets.database, assets.scp, assets.audit)):
        pytest.skip("Local MyCAD split audit and PTB-XL v1.0.3 assets required")
    frame = pd.read_csv(assets.database, usecols=["strat_fold", "filename_hr"])
    closed = set(frame.loc[frame.strat_fold == 10, "filename_hr"].str.rsplit("/", n=1).str[-1])
    _guard_h5(monkeypatch, closed)
    data = vault.DataVault()
    assert data.counts == {"fit": 17_072, "dev": 2_146, "test": 2_155}
    for split in ("fit", "dev"):
        x, y = next(data.iter_batches(split, batch_size=2))
        assert x.shape == (2, 12, 5000) and x.dtype == np.float32
        assert np.all(y.sum(axis=1) > 0) and set(np.unique(y)) <= {0, 1}
    with pytest.raises(PermissionError):
        data.load("test")
