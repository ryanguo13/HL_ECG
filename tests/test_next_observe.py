import numpy as np
import pytest

from scripts.next_hl.observe import PARTS, assemble, chunks, encode, package, training_indices


def test_refit_training_membership_and_shards():
    fold = np.arange(2049) % 5
    assert len(PARTS) == 15
    for held in PARTS:
        ids = training_indices(fold, held)
        assert set(fold[ids]).isdisjoint(held)
        assert len(ids) == (~np.isin(fold, held)).sum()
    with pytest.raises(ValueError):
        training_indices(fold, ())
    jobs = list(chunks(fold))
    np.testing.assert_array_equal(np.sort(np.concatenate([ids for _, ids in jobs])), np.arange(len(fold)))
    assert all(np.all(fold[ids] == int(key[0])) for key, ids in jobs)


def test_shared_local_features_match_two_separate_t_pipelines():
    x = np.random.default_rng(31).normal(size=(6, 12, 5000)).astype(np.float32)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1), package() as mod:
        dictionaries = {str(i): mod.training.fit_dictionary(x[i:i+2]) for i in (0, 2)}
        data = encode(mod.inference, x[4:], dictionaries)
        assert not np.array_equal(data["0"], data["2"])
        for key, d in dictionaries.items():
            np.testing.assert_array_equal(assemble(data["fixed"], data[key]),
                                          mod.inference.features_batch(x[4:], d))
