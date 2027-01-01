"""Materialize the preregistered seed ablation without duplicating source in Git."""

from pathlib import Path


def build(seed: Path, output: Path) -> None:
    source = (seed / "inference.py").read_bytes()
    switch = b"INCLUDE_CORRELATIONS = True"
    if source.count(switch) != 1:
        raise ValueError("The seed correlation switch changed")
    output.mkdir(parents=True, exist_ok=False)
    (output / "inference.py").write_bytes(source.replace(switch, b"INCLUDE_CORRELATIONS = False"))
    (output / "training.py").write_bytes((seed / "training.py").read_bytes())


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build(root / "policies/seed_v0", root / "results/cache/sources/seed_univariate")
