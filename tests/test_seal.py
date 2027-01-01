"""Exercise finalization on a throwaway synthetic tree only."""

from hashlib import sha256

import pytest

from harness import seal


@pytest.fixture
def selected(tmp_path, monkeypatch):
    root = tmp_path / "selected"
    monkeypatch.setattr(seal, "SELECTED", root)
    (root / "choice").mkdir(parents=True)
    return root


def sign_fixture(root):
    manifest = "".join(
        f"{sha256((root / name).read_bytes()).hexdigest()}  {name}\n"
        for name in seal.PAYLOAD
    )
    (root / "seal.sha256").write_bytes(manifest.encode())


@pytest.fixture
def signed(selected):
    for name in seal.PAYLOAD:
        (selected / name).write_bytes(name.encode())
    sign_fixture(selected)
    return selected


def test_no_seal_or_placeholder_never_unseals(selected):
    with pytest.raises(PermissionError):
        seal.require_seal()
    (selected / "seal.sha256").write_bytes(b"0" * 64)
    with pytest.raises(PermissionError):
        seal.require_seal()


@pytest.mark.parametrize("name", [*seal.PAYLOAD, "seal.sha256"])
def test_changed_file_fails_closed(signed, name):
    digest = seal.require_seal()
    path = signed / name
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(PermissionError):
        seal.claim_test_once(digest)
    assert not (signed / "fold10.claim").exists()


def test_undeclared_deployment_files_rejected(signed):
    (signed / "choice" / "helper.py").touch()
    with pytest.raises(PermissionError):
        seal.require_seal()


def test_empty_freeze_fails_even_with_matching_hash(signed):
    (signed / "freeze.md").write_bytes(b"   ")
    sign_fixture(signed)
    with pytest.raises(PermissionError):
        seal.require_seal()


def test_single_claim_persists_across_seals(signed):
    snapshot = seal.sealed_policy()
    assert snapshot.source == b"choice/inference.py"
    assert snapshot.digest == sha256((signed / "seal.sha256").read_bytes()).hexdigest()
    (signed / "freeze.md").write_bytes(b"changed")
    sign_fixture(signed)
    with pytest.raises(PermissionError, match="changed"):
        seal.claim_test_once(snapshot.digest)
    digest = seal.require_seal()
    seal.claim_test_once(digest)
    assert (signed / "fold10.claim").read_text().strip() == digest
    with pytest.raises(PermissionError, match="claimed"):
        seal.claim_test_once(digest)
    (signed / "freeze.md").write_bytes(b"new selection")
    sign_fixture(signed)
    with pytest.raises(PermissionError, match="claimed"):
        seal.claim_test_once(seal.require_seal())
