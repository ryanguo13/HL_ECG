"""Exercise the one-shot writer only with synthetic arrays and a mock evaluator."""

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import frozen_run as run


DIGEST = "a" * 64


def _forbidden():
    pytest.fail("Unexpected seal access or evaluation")


@pytest.fixture(autouse=True)
def local_only(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(run.seal, "require_seal", _forbidden)
    monkeypatch.setattr(run.evaluate_policy, "evaluate_frozen", _forbidden)
    return run._destination()


@pytest.fixture
def sample():
    s = run._synthetic()
    return replace(s, summary={**s.summary, "seal_digest": DIGEST})


def test_default_rehearsal_avoids_seal_and_real_destination(local_only, capsys):
    run.main([])
    assert "Synthetic persistence rehearsal passed" in capsys.readouterr().out
    assert not local_only.parents[2].exists()
    with pytest.raises(SystemExit):
        run.main(["--exec", DIGEST])


@pytest.mark.parametrize("bad", ["", "a" * 63, "a" * 65, "A" * 64, "z" * 64])
def test_invalid_digest_does_not_even_read_seal(local_only, bad):
    with pytest.raises(PermissionError):
        run.main(["--execute", bad])
    assert not local_only.parents[2].exists()


@pytest.mark.parametrize("digests", [["b" * 64], [DIGEST, "b" * 64]])
def test_wrong_or_changed_seal_never_calls_evaluator(local_only, monkeypatch, digests):
    monkeypatch.setattr(run.seal, "require_seal", iter(digests).__next__)
    with pytest.raises(PermissionError):
        run.main(["--execute", DIGEST])
    assert not local_only.exists()


def test_mock_execution_reserves_syncs_reloads_and_refuses_overwrite(local_only, sample, monkeypatch):
    path = local_only
    events = []
    real_sync = os.fsync

    def sync(fd):
        real_sync(fd)
        events.append("sync")

    def evaluate():
        assert "sync" in events
        assert path.with_suffix(".partial").is_file() and not path.exists()
        events.append("evaluate")
        return sample

    monkeypatch.setattr(run.seal, "require_seal", lambda: DIGEST)
    monkeypatch.setattr(run.evaluate_policy, "evaluate_frozen", evaluate)
    monkeypatch.setattr(os, "fsync", sync)
    run.main(["--execute", DIGEST])
    assert events.count("evaluate") == 1 and events[-1] == "sync"
    assert list(path.parent.iterdir()) == [path]
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"y", "p", "thresholds", "summary_json"}
        assert json.loads(archive["summary_json"].item())["seal_digest"] == DIGEST
    loaded = run.load_result(expected_digest=DIGEST)
    assert loaded.summary == sample.summary
    for key in ("targets", "probabilities", "thresholds"):
        np.testing.assert_array_equal(getattr(loaded, key), getattr(sample, key))
        assert not getattr(loaded, key).flags.writeable
    with pytest.raises(ValueError, match="seal digest"):
        run.load_result(path, expected_digest="b" * 64)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        run.main(["--execute", DIGEST])
    assert path.read_bytes() == original and events.count("evaluate") == 1


@pytest.mark.parametrize("failure", ["space", "sync", "readback", "redirect"])
def test_preflight_faults_do_not_consume_claim(local_only, monkeypatch, failure):
    def fail(*args, **kwargs):
        raise OSError("simulated storage failure")

    monkeypatch.setattr(run.seal, "require_seal", lambda: DIGEST)
    if failure == "space":
        monkeypatch.setattr(run.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    elif failure == "sync":
        monkeypatch.setattr(os, "fsync", fail)
    elif failure == "readback":
        monkeypatch.setattr(run, "load_result", fail)
    else:
        original = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda p: p == local_only.parents[1] or original(p))
    with pytest.raises(OSError):
        run.main(["--execute", DIGEST])
    assert not local_only.parent.exists()


def test_evaluation_error_cannot_trigger_retry(local_only, monkeypatch):
    calls = []

    def fail():
        calls.append(1)
        raise RuntimeError("claim may have been consumed")

    monkeypatch.setattr(run.seal, "require_seal", lambda: DIGEST)
    monkeypatch.setattr(run.evaluate_policy, "evaluate_frozen", fail)
    with pytest.raises(RuntimeError, match="consumed"):
        run.main(["--execute", DIGEST])
    with pytest.raises(FileExistsError):
        run.main(["--execute", DIGEST])
    assert calls == [1] and not local_only.exists()


def test_occupied_partial_or_result_blocks_producer(tmp_path):
    target = tmp_path / "result.npz"
    for path in (target.with_suffix(".partial"), target):
        path.write_bytes(b"occupied")
        with pytest.raises(FileExistsError):
            run._capture(target, DIGEST, _forbidden)
        assert path.read_bytes() == b"occupied"


def test_concurrent_publication_preserves_both_files(tmp_path, sample):
    path = tmp_path / "result.npz"

    def evaluate():
        path.write_bytes(b"other writer")
        return sample

    with pytest.raises(FileExistsError):
        run._capture(path, DIGEST, evaluate)
    assert path.read_bytes() == b"other writer"
    assert run.load_result(path.with_suffix(".partial"), expected_digest=DIGEST).summary == sample.summary


@pytest.mark.parametrize("bad", ["labels", "shape", "probability", "threshold", "classes",
                                  "bytes", "digest", "metrics", "undefined"])
def test_post_save_validation_preserves_original_archive(tmp_path, sample, bad):
    if bad == "labels":
        sample.targets[0] = 0
    elif bad == "shape":
        sample = replace(sample, probabilities=sample.probabilities[:-1])
    elif bad == "probability":
        sample.probabilities[2, 3] = np.nan
    elif bad == "threshold":
        sample.thresholds[0] = 1.1
    elif bad == "classes":
        sample.summary["classes"].reverse()
    elif bad == "bytes":
        sample.summary["deployment_bytes"] += 1
    elif bad == "digest":
        sample.summary["seal_digest"] = "b" * 64
    else:
        sample.summary["metrics"]["threshold_free"]["macro_auroc"] = -1 if bad == "metrics" else np.nan
    path = tmp_path / "result.npz"
    with pytest.raises(ValueError):
        run._capture(path, DIGEST, lambda: sample)
    assert path.is_file() and not path.with_suffix(".partial").exists()
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["p"], sample.probabilities)


def test_loader_rejects_permutations_and_objects(tmp_path, sample):
    path = tmp_path / "result.npz"
    run._capture(path, DIGEST, lambda: sample)
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    bad = tmp_path / "reordered.npz"
    fields["y"], fields["p"] = fields["y"][::-1], fields["p"][::-1]
    np.savez(bad, **fields)
    with pytest.raises(ValueError, match="checksum"):
        run.load_result(bad)
    # A bare object header exercises the refusal without ever writing pickle.
    with ZipFile(tmp_path / "unsafe.npz", "x") as archive:
        for name, array in fields.items():
            with archive.open(name + ".npy", "w") as entry:
                if name == "summary_json":
                    np.lib.format.write_array_header_1_0(
                        entry, {"descr": "|O", "fortran_order": False, "shape": ()}
                    )
                else:
                    np.save(entry, array, allow_pickle=False)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        run.load_result(tmp_path / "unsafe.npz")
