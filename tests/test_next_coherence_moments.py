"""Analytic and synthetic controls for the independent outer O check."""

from hashlib import sha256

import numpy as np
import pytest

from scripts.next_hl import coherence_moments as audit


def _example():
    # Beat amplitudes 1..5 and exactly opposite first/second half-windows.
    z = np.zeros((200, 16))
    z[:, 0] = np.repeat(np.arange(1., 6.), 40) * np.tile(np.repeat([1., -1.], 20), 5)
    q = np.zeros((200, 24))
    q[:, 0] = 1.
    explicit = audit._explicit(z, q, np.zeros((24, 16)), np.ones((24, 16)))
    return np.stack((explicit, np.zeros_like(explicit))), np.full(24, 1/24)


def test_signed_common_energy_and_cosines_with_an_unsupported_row():
    a, priors = _example()
    np.testing.assert_array_equal(a[0, :, 0, 0], [11., 9., 2., 8., 3., -9., 20.])
    assert np.count_nonzero(a) == 7
    values, gap = audit._measure(a, priors)
    assert gap == 0. and np.isnan(values[1]).all()
    np.testing.assert_allclose(values[0], [9/11, 8/11, -9/11,
                                           (np.sqrt(72) + np.sqrt(6)) / 11,
                                           (-9 + np.sqrt(40)) / np.sqrt(11*29)])
    row = audit._summary(values)
    assert (row["n"], row["supported"], row["zero_energy"]) == (2, 1, 1)
    assert row["sum_C_over_sum_M"]["Oshift"] == [-9/11] * 3
    assert audit._summary(values[1:])["cosine_with_O"]["Oskip"] is None
    assert max(audit._replay_errors(a, a.copy(), priors).values()) < 1e-14


def test_decomposition_and_replay_reject_distinct_faults():
    a, priors = _example()
    wrong = a.copy()
    wrong[0, 2, 0, 0] = -1.
    with pytest.raises(ValueError, match="negative"):
        audit._measure(wrong, priors)
    wrong[0, 2, 0, 0] = 3.
    with pytest.raises(ValueError, match="decomposition"):
        audit._measure(wrong, priors)
    with pytest.raises(ValueError, match="replay"):
        audit._replay_errors(a, wrong, priors)


def test_held_reads_only_the_matching_partition_and_checks_both_digests(tmp_path, monkeypatch):
    obs = audit.observe
    monkeypatch.setattr(obs, "DIC", tmp_path)
    monkeypatch.setattr(audit.design, "CACHE", tmp_path)
    fold = np.array([1, 3, 0, 4, 2, 0], dtype=np.uint8)
    ids = np.array([2, 5])
    train = np.array([0, 1, 3, 4], dtype="<i8")
    stamp = sha256(train.tobytes()).hexdigest()
    moments, priors = _example()
    ds, shard = tmp_path / "0.npz", tmp_path / "0" / "0-00.npz"
    obs.save(ds, gmm_priors=priors)
    obs.save(shard, rows=ids, moments=moments)
    lock = dict(training={"0": stamp}, hashes={"0-00": {"0": obs.digest(shard)}})
    dictionaries = {"0": dict(n=4, indices_sha256=stamp, dictionary_sha256=obs.digest(ds))}
    held, d, data, n = audit._held(0, fold, lock, dictionaries)
    assert n == 1
    np.testing.assert_array_equal(held, ids)
    np.testing.assert_array_equal(data, moments)
    np.testing.assert_array_equal(d["gmm_priors"], priors)
    shard.write_bytes(b"bad")
    with pytest.raises(ValueError, match="shard or digest"):
        audit._held(0, fold, lock, dictionaries)
    ds.write_bytes(b"bad")
    with pytest.raises(ValueError, match="training rows or dictionary"):
        audit._held(0, fold, lock, dictionaries)
