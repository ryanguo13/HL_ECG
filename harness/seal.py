"""Verify a fixed Track A deployment and consume one local final-test claim.

There is deliberately no signing or unlocking command in the exploration
harness. A seal documents integrity, not the identity of its author. The
trusted workspace and its reviewed history enforce who can finalize a policy.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import os

SELECTED = Path(__file__).resolve().parents[1] / "policies" / "selected"
PAYLOAD = ("freeze.md", "choice/inference.py", "choice/weights.npz", "choice/thresholds.npy")
_CLAIM = "fold10.claim"


@dataclass(frozen=True)
class SealedPolicy:
    digest: str
    source: bytes
    weights: bytes
    thresholds: bytes


def _regular_path(name: str) -> Path:
    path = SELECTED / name
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise PermissionError(f"Fold 10 locked: missing or redirected {name}")
    return path


def sealed_policy() -> SealedPolicy:
    """Load the same byte snapshots used to verify the exact SHA-256 manifest."""
    try:
        seal = _regular_path("seal.sha256").read_bytes()
        choice = SELECTED / "choice"
        if choice.resolve() != choice or {p.name for p in choice.iterdir()} != {
            Path(name).name for name in PAYLOAD[1:]
        }:
            raise PermissionError("Fold 10 locked: unexpected deployment contents")
        files = {name: _regular_path(name).read_bytes() for name in PAYLOAD}
        if not all(files.values()) or not files["freeze.md"].decode("utf-8").strip():
            raise PermissionError("Fold 10 locked: empty payload or freeze record")
        expected = "".join(
            f"{sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
        ).encode("ascii")
        if seal != expected:
            raise PermissionError("Fold 10 locked: SHA-256 manifest mismatch")
        return SealedPolicy(sha256(seal).hexdigest(), *(files[name] for name in PAYLOAD[1:]))
    except (OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, PermissionError):
            raise
        raise PermissionError("Fold 10 locked: unreadable seal or payload") from exc


def require_seal() -> str:
    return sealed_policy().digest


def claim_test_once(expected_digest: str) -> None:
    """Claim before reading any test label or waveform, including on a failed run."""
    if require_seal() != expected_digest:
        raise PermissionError("Fold 10 locked: deployment changed since verification")
    try:
        with (SELECTED / _CLAIM).open("x", encoding="ascii", newline="\n") as fp:
            fp.write(expected_digest + "\n")
            fp.flush()
            os.fsync(fp.fileno())
    except OSError as exc:
        raise PermissionError("Fold 10 locked: already claimed or cannot record claim") from exc
