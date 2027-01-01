"""Run the actual T deployment and writer against a throwaway synthetic vault."""

from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from harness import data_vault, seal
from scripts import frozen_run


_ROOT = Path(__file__).resolve().parents[1]
_T = _ROOT / "policies/selected/choice"
if not _T.is_dir():
    _T = _ROOT / "results/cache/T"
_DIGESTS = {
    "inference.py": "14582fd0dd6f7e1f419cb486ce47979f140ba2ad3e0dca756a03c688f5d616e0",
    "weights.npz": "d89d62afe92516c41f7fdab64d7415d02329b889552df29d25ee224cc7d0ba45",
    "thresholds.npy": "551545fd5dbca420c816c1eb5dec1b083fdda3b617601a9b827c0e1ddea921fa",
}
_N = 10


def _synthetic_assets(root, *, bad_ecg):
    h5, database, scp, audit = (root / name for name in ("tiny.h5", "db.csv", "scp.csv", "audit.json"))
    classes = frozen_run.SUPERCLASS_NAMES
    scp.write_text(",diagnostic,diagnostic_class\n" + "".join(
        f"{name},1,{name}\n" for name in classes
    ), encoding="utf-8")
    order = sha256()
    rows = []
    with h5py.File(h5, "w", track_order=True) as handle:
        for i in range(1, _N + 1):
            name = f"{i:05d}_hr"
            rows.append(f"{i},{i},10,{name}\n")
            order.update(f"{name},{i},{i},10\n".encode())
            group = handle.create_group(name)
            group.attrs.update(ID=i, fs=500, label=classes[(i - 1) % len(classes)])
            # Vary peak timing and voltage. Include a flat line to exercise the fallback.
            phase = np.arange(5000) % (360 + 10 * i) - 180
            pulse = (i - 1) * np.exp(-(phase / 9.) ** 2)
            ecg = (np.linspace(-.08, .12, 12)[:, None] * pulse).astype(np.float32)
            if bad_ecg and i == _N:
                ecg[0, 0] = np.nan
            group.create_dataset("ecg", data=ecg)
    database.write_text("ecg_id,patient_id,strat_fold,filename_hr\n" + "".join(reversed(rows)),
                        encoding="utf-8")
    counts = {"train": 0, "val": 0, "test": _N}
    audit.write_text(json.dumps({
        "h5_path": str(h5), "total_records": _N,
        "split_verification": {
            "ptbxl_strat_fold": {
                "counts": counts,
                "patient_overlap_counts": {"train_val": 0, "train_test": 0, "val_test": 0},
            },
            "stratified_seed42": {"counts": counts},
        },
    }), encoding="utf-8")
    stat = h5.stat()
    return data_vault._Assets(h5, database, scp, audit, (stat.st_size, stat.st_mtime_ns),
                              order.hexdigest(), sha256(scp.read_bytes()).hexdigest(), (0, 0, _N))


@pytest.mark.integration
@pytest.mark.parametrize("fault", [None, "waveform", "publication"])
def test_t_through_one_shot_pipeline(tmp_path, monkeypatch, fault):
    if not _T.is_dir():
        pytest.skip("Local T deployment cache required")
    root = tmp_path.resolve()
    selected = root / "policies/selected"
    monkeypatch.setattr(seal, "SELECTED", selected)
    monkeypatch.setattr(data_vault, "_ASSETS", _synthetic_assets(root, bad_ecg=fault == "waveform"))
    monkeypatch.setattr(frozen_run, "ROOT", root)
    monkeypatch.setattr(frozen_run, "_SHAPE", (_N, 5))
    (selected / "choice").mkdir(parents=True)
    (selected / "freeze.md").write_bytes(b"Synthetic rehearsal only.\n")
    for name, digest in _DIGESTS.items():
        content = (_T / name).read_bytes()
        assert sha256(content).hexdigest() == digest
        (selected / "choice" / name).write_bytes(content)
    manifest = "".join(
        f"{sha256((selected / name).read_bytes()).hexdigest()}  {name}\n" for name in seal.PAYLOAD
    ).encode("ascii")
    (selected / "seal.sha256").write_bytes(manifest)
    expected = sha256(manifest).hexdigest()
    claim = selected / "fold10.claim"
    path = root / "results/cache/frozen_run/result.npz"
    partial = path.with_suffix(".partial")
    assert frozen_run._destination() == path
    if fault == "publication":
        publish = frozen_run._publish

        def interrupt(source, destination):
            if destination == path:  # Allow the earlier storage probe to finish.
                raise OSError("interrupted publication")
            publish(source, destination)

        monkeypatch.setattr(frozen_run, "_publish", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            frozen_run.main(["--execute", expected])
        assert not path.exists()
    elif fault == "waveform":
        with pytest.raises(ValueError, match="Non-finite PTB-XL waveform"):
            frozen_run.main(["--execute", expected])
        assert not path.exists() and partial.read_bytes() == b""
    else:
        frozen_run.main(["--execute", expected])
        assert not partial.exists()
    assert claim.read_bytes() == (expected + "\n").encode("ascii")
    if fault != "waveform":
        result = frozen_run.load_result(partial if fault else path, expected_digest=expected)
        np.testing.assert_array_equal(result.targets, np.tile(np.eye(5, dtype=int), (2, 1)))
        np.testing.assert_array_equal(result.thresholds, np.load(_T / "thresholds.npy", allow_pickle=False))
        assert result.summary["deployment_bytes"] == 115_082
        assert result.summary["inference_sha256"] == _DIGESTS["inference.py"]
        assert result.summary["weights_sha256"] == _DIGESTS["weights.npz"]
        assert np.ptp(result.probabilities, axis=0).min() > 0
