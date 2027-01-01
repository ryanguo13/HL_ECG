"""Contract for the two audited modules in a Track A policy directory.

training.fit receives only fit waveforms and targets. Its numeric artifact
is serialized by the harness. inference.Predictor receives only the restored
artifact. Each call to predict_proba receives an isolated, read-only ECG.
"""

from typing import Mapping, Protocol, TypeAlias

import numpy as np

ECG_SHAPE = (12, 5000)
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
Artifact: TypeAlias = Mapping[str, np.ndarray]


class Trainer(Protocol):
    def fit(self, X_fit: np.ndarray, y_fit: np.ndarray) -> Artifact: ...


class Predictor(Protocol):
    def __init__(self, artifact: Artifact) -> None: ...

    def predict_proba(self, x_12x5000: np.ndarray) -> np.ndarray: ...
