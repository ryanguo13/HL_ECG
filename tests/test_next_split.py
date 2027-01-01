import json
from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import split


def test_nested_groups_never_share_a_patient():
    patients = np.repeat(np.arange(1, 81), np.arange(80) % 3 + 1)
    folds = split.grouped(patients)
    np.testing.assert_array_equal(folds, split.grouped(patients))
    for out, inner in permutations(split.FOLDS, 2):
        train = ~np.isin(folds, (out, inner))
        a, b, c = (set(patients[m]) for m in [train, folds == out, folds == inner])
        assert not a & b and not b & c and not a & c
        assert len(a | b | c) == 80


@pytest.mark.parametrize("bad", [[1, 1], [1, 2, 3, 4, 0], [[1, 2]], [1.1, 2]])
def test_bad_groups_raise(bad):
    with pytest.raises(ValueError):
        split.grouped(bad)


def test_excluded_records_never_opened(monkeypatch):
    class Store(dict):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __getitem__(self, key):
            assert key.startswith("fit")
            return super().__getitem__(key)

    raw = Store(dev=None, excluded=None)
    raw.update({f"fit{i}": i for i in range(51)})
    v = split.vault
    monkeypatch.setattr(v, "_groups", lambda a, k: {
        key: (i + 1, 9 if key == "dev" else 10 if key == "excluded" else 8)
        for i, key in enumerate(k)})
    monkeypatch.setattr(v, "_check_version", lambda a: None)
    monkeypatch.setattr(v, "_codebook", lambda a: {})
    monkeypatch.setattr(v, "_label", lambda i, p, c: (0,) * 5 if i == 50 else
                        tuple((i + j) % 2 for j in range(5)))
    monkeypatch.setattr(split.h5py, "File", lambda *args: raw)
    monkeypatch.setattr(split, "_check_labels", lambda a, n: split.EXPECTED)
    rows, y, fold, info = split.read_fit()
    assert len(rows) == len(fold) == len(y) == info["patients"] == 50
    assert rows[0][0] == "fit0" and rows[-1][0] == "fit49"


def test_lock_rejects_manifest_drift(monkeypatch):
    info = json.loads(split.MANIFEST.read_bytes())
    assert info["n"] == 17072 and info["labels_sha256"] == split.EXPECTED
    assert sum(f["patients"] for f in info["folds"]) == info["patients"] == 14817
    info["folds"][0]["n"] -= 1
    monkeypatch.setattr(split, "read_fit", lambda: (None, None, None, info))
    with pytest.raises(ValueError, match="preregistration"):
        split.locked_fit()
