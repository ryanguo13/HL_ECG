"""Fit-only evaluation boundary. Patient identities never leave this module."""

from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import GroupKFold

from harness import data_vault as vault
from harness.metrics import SUPERCLASS_NAMES
from scripts.record_run import _check_labels

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "arena/next"
PRIVATE = ROOT / "results/cache/next_hl"
MANIFEST = PUBLIC / "split.json"
FOLDS = tuple(range(5))
EXPECTED = "6aa29f80d67ce9307bc33500aceadeb7124d35482331476f6ece27f62ef0e764"


def grouped(patients):
    """Five disjoint validation groups. The inner folds reuse the other four."""
    patients = np.asarray(patients)
    if patients.ndim != 1 or patients.dtype.kind not in "iu" or np.any(patients <= 0):
        raise ValueError("Invalid grouping vector")
    fold = np.full(len(patients), 255, dtype=np.uint8)
    for i, (train, valid) in enumerate(GroupKFold(5).split(patients, groups=patients)):
        if (np.any(fold[valid] != 255) or np.intersect1d(patients[train], patients[valid]).size
                or len(train) + len(valid) != len(fold)):
            raise ValueError("Repeated validation rows or shared patients")
        fold[valid] = i
    if set(np.unique(fold)) != set(FOLDS):
        raise ValueError("Incomplete group assignment")
    return fold


def read_fit():
    """Check release/order and project only grouping metadata before any group access."""
    assets = vault._ASSETS
    vault._check_version(assets)
    codes = vault._codebook(assets)
    rows, patients = [], []
    with h5py.File(assets.h5, "r") as h5:
        order = tuple(h5.keys())
        groups = vault._groups(assets, order)
        for key in order:
            pid, official = groups[key]
            if not 1 <= official <= 8:
                continue
            target = vault._label(h5[key], pid, codes)
            if any(target):
                rows.append((key, target))
                patients.append(pid)
    y = np.asarray([row[1] for row in rows], dtype=np.int64)
    if _check_labels(y, 17072) != EXPECTED:
        raise ValueError("Unexpected fit labels/order")
    fold = grouped(patients)
    summary = describe(y, fold, np.asarray(patients))
    return tuple(rows), y, fold, summary


def describe(y, fold, patients):
    parts = []
    for i in FOLDS:
        mask = fold == i
        a = y[mask]
        if np.any(a.sum(0) == 0) or np.any(a.sum(0) == len(a)):
            raise ValueError("A fold lacks positive or negative support")
        parts.append(dict(outer=i, n=len(a), patients=len(np.unique(patients[mask])),
                          positives=a.sum(0).tolist(), labels_sha256=_check_labels(a, len(a))))
    n_groups = len(np.unique(patients))
    if sum(p["patients"] for p in parts) != n_groups or sum(p["n"] for p in parts) != len(y):
        raise ValueError("Incomplete or overlapping folds")
    return dict(method="GroupKFold(5, shuffle=False); inner = other four groups",
                classes=list(SUPERCLASS_NAMES), n=len(y), patients=n_groups,
                labels_sha256=_check_labels(y, len(y)), assignment_u8_sha256=sha256(fold.tobytes()).hexdigest(),
                folds=parts)


def locked_fit():
    rows, y, fold, summary = read_fit()
    if summary != json.loads(MANIFEST.read_bytes()):
        raise ValueError("Split differs from preregistration")
    return rows, y, fold


def write_manifest():
    summary = read_fit()[3]
    encoded = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if MANIFEST.exists():
        if MANIFEST.read_text(encoding="utf-8") != encoded:
            raise ValueError("Refusing to replace split")
    else:
        MANIFEST.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    write_manifest()
