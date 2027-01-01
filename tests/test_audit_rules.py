"""Synthetic Track A policy audits. No dataset or network access required."""

import builtins
import os
import socket
import sys
from types import ModuleType

import numpy as np
import pytest

from harness.audit_rules import PolicyViolation, audit_source, audit_source_tree, runtime_guard


@pytest.mark.parametrize("source", [
    "import torch.nn as n",
    "from torch import nn as layers",
    "import torch as t\nlayer = t.nn.Linear",
    "from torch.autograd import grad as g",
    "import torch as t\nopt = t.optim.AdamW",
    "import torch as t\nx = t.ones(1, requires_grad=True)",
    "x = f(requires_grad=flag)",
    "x.requires_grad = True",
    "x.requires_grad_(True)",
    "x.backward()",
    "import torch as t\nwith t.inference_mode(False): pass",
    "from scipy import optimize as so",
    "import scipy as sp\ntrain = sp.optimize.minimize",
    "import xgboost as xgb",
    "from lightgbm import LGBMClassifier as C",
    "from sklearn.ensemble import HistGradientBoostingClassifier as H",
    "from sklearn.neural_network import MLPClassifier",
    "from sklearn.linear_model import SGDRegressor",
    "from sklearn.random_projection import GaussianRandomProjection",
    "from sklearn.decomposition import NMF",
    "from sktime.transformations.panel.rocket import MiniRocket",
    "class RandomProjectionLayer: pass",
    "def mini_rocket(x): pass",
    "class ELM: pass",
    "import requests as r",
    "from openai import OpenAI",
    "from urllib.request import urlopen",
    "from pathlib import Path",
    "import h5py",
    "from harness.data_vault import DataVault",
    "import subprocess",
    "from ..inference import weights",
    "from .inference import *",
    "from numpy import load as read",
    "import numpy as n\nread = n.fromfile",
    "import numpy as n\nread = n.lib.format.open_memmap",
    "m = __import__('os')",
    "def f(x): return getattr(x, 'patient' + '_id')",
    "read = open",
    "x = foo.__globals__",
    "exec(code)",
    "def fit(x, teacher_logits): pass",
    "x = records['QRS_on']",
    "x = y.T_off",
    "x = record.get('QRS_off')",
    "x = y.patient_id",
    "x = record['ecg_id']",
    "x = record.get('filename_hr')",
    "x = record['report']",
    "x = record.age",
    "x = record['sex']",
])
def test_disallowed_in_both_stages(source):
    for stage in ("training.py", "inference.py"):
        with pytest.raises(PolicyViolation, match=stage):
            audit_source(source, stage)


def test_tree_checks_every_python_source_and_reports_location(tmp_path):
    with pytest.raises(PolicyViolation, match="no policy sources"):
        audit_source_tree(tmp_path)
    (tmp_path / "training.py").write_text("import numpy as np")
    nested = tmp_path / "sub"
    nested.mkdir()
    path = nested / "extra.py"
    path.write_text("if False:\n    import tensorflow as tf\n")
    with pytest.raises(PolicyViolation, match="extra.py:2:"):
        audit_source_tree(tmp_path)
    path.write_text("if")
    with pytest.raises(PolicyViolation, match="invalid Python"):
        audit_source_tree(tmp_path)
    path.write_text("from scipy.signal import find_peaks")
    audit_source_tree(tmp_path)


def test_legal_math_and_local_keypoint_detection():
    source = b"""
from __future__ import annotations
from policies.interface import ECG_SHAPE
import numpy as np
from scipy import fft, ndimage, signal, linalg, special, stats
import pywt

class Predictor:
    def __init__(self):
        self._kernel = np.ones(3)

    def features(self, x):
        # Local waveform timing is legal, even when named after the interval.
        qrs_on = signal.find_peaks(x, height=0.0)[0]
        x = (x - x.mean()) / x.std()
        x = x.clip(x.min(), x.max())
        y = ndimage.median_filter(x, size=3)
        power = np.abs(fft.rfft(np.gradient(y)))
        a = pywt.wavedec(x, 'db2', level=2)[0]
        return special.expit(linalg.solve(np.eye(2), [power[1], stats.skew(a)]))
"""
    audit_source(source, "inference.py")
    code = compile(source, "inference.py", "exec")
    namespace = {"__name__": "_hl_candidate.inference"}
    x = np.linspace(-1, 1, 5000)
    with runtime_guard():
        exec(code, namespace)
        features = namespace["Predictor"]().features(x)
    assert np.isfinite(features).all() and features.shape == (2,)


def test_training_imports_only_the_preloaded_local_module(monkeypatch):
    source = "from .inference import features\nfrom sklearn.isotonic import IsotonicRegression"
    audit_source(source, "training.py")
    with pytest.raises(PolicyViolation):
        audit_source(source, "inference.py")
    package = ModuleType("_hl_candidate")
    inference = ModuleType("_hl_candidate.inference")
    inference.features = np.mean
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, inference.__name__, inference)
    code = compile(source, "training.py", "exec")
    namespace = {"__name__": "_hl_candidate.training", "__package__": "_hl_candidate"}
    with runtime_guard():
        exec(code, namespace)
    assert namespace["features"] is np.mean


@pytest.mark.parametrize("source", [
    "import torch as t\nwith t.inference_mode(): x = t.eye(3, requires_grad=False)",
    "import numpy as np\nrng = np.random.default_rng(123)",
])
def test_training_only_math(source):
    audit_source(source, "training.py")
    with pytest.raises(PolicyViolation):
        audit_source(source, "inference.py")


def test_closed_form_and_dictionary_math_under_guard():
    source = """
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.isotonic import IsotonicRegression
from scipy.linalg import cho_factor, cho_solve
import numpy as np
x = np.random.default_rng(2026).normal(size=(80, 4))
z = PCA(n_components=3, svd_solver="full").fit_transform(x)
dictionary = GaussianMixture(n_components=2, covariance_type="diag", random_state=1)
features = dictionary.fit(z).predict_proba(z)
y = x[:, 0] > 0
w = cho_solve(cho_factor(features.T @ features + np.eye(2)), features.T @ y)
p = IsotonicRegression().fit_transform(features @ w, y)
"""
    audit_source(source, "training.py")
    code = compile(source, "training.py", "exec")
    namespace = {"__name__": "_hl_candidate.training"}
    with runtime_guard():
        exec(code, namespace)
    assert np.isfinite(namespace["p"]).all()


@pytest.mark.parametrize("source", [
    "import os",
    "import torch.nn",
    "from torch import autograd",
    "from sklearn.ensemble import GradientBoostingClassifier",
    "from pathlib import Path",
    "import socket",
    "from numpy import load",
])
def test_cached_and_unloaded_imports_are_checked_at_runtime(source):
    # Exercise runtime checks independently of AST checks. Nothing is downloaded.
    code = compile(source, "candidate.py", "exec")
    with pytest.raises(PolicyViolation):
        with runtime_guard():
            exec(code, {"__name__": "_hl_candidate.training"})


def test_prebound_io_and_socket_and_cleanup(tmp_path):
    path = tmp_path / "sentinel"
    path.write_text("untouched")
    before = builtins.__import__
    for operation in (path.read_bytes, lambda: path.write_text("changed"),
                      lambda: os.listdir(tmp_path), socket.socket):
        with pytest.raises(PolicyViolation, match="runtime event"):
            with runtime_guard(), runtime_guard():
                operation()
        assert builtins.__import__ is before
        assert path.read_text() == "untouched"


def test_catching_a_denial_cannot_make_the_run_pass(tmp_path):
    with pytest.raises(PolicyViolation, match="open"):
        with runtime_guard():
            try:
                (tmp_path / "unused").read_bytes()
            except Exception:
                pass
    with runtime_guard():
        np.ones(3).sum()


def test_optional_torch_math_is_gradient_free():
    torch = pytest.importorskip("torch")
    prior = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
    with runtime_guard():
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        a = torch.eye(2)
        out = torch.linalg.solve(a, a)
        assert not out.requires_grad
    with pytest.raises(PolicyViolation, match="autograd"):
        with runtime_guard():
            torch.zeros(1, requires_grad=True)
    base = torch.nn.Module
    original = base.__init__
    with pytest.raises(PolicyViolation, match="torch.nn.Module"):
        with runtime_guard():
            base.__init__(None)
    assert base.__init__ is original
    assert (torch.is_inference_mode_enabled(), torch.is_grad_enabled()) == prior
