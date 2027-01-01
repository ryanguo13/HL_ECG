"""Track A compliance checks for candidate source and execution.

Audit the exact bytes to be compiled, then execute the compiled modules, fit
and predict under runtime_guard. Only the harness may do I/O. These checks
catch policy mistakes and common evasions in reviewed code. They are not an
OS sandbox or a proof of the mathematical method or provenance of constants.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import re
import sys
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from threading import RLock
from typing import Iterator


class PolicyViolation(RuntimeError):
    """A Track A policy violated an audit rule."""


# Use the same small public dependency surface for source and runtime imports.
# In particular, importing sklearn wholesale would expose gradient estimators.
_MODULES = frozenset("""
    __future__ bisect cmath collections collections.abc dataclasses enum functools
    heapq itertools math statistics typing policies.interface pywt
    numpy numpy.fft numpy.lib.stride_tricks numpy.linalg numpy.polynomial
    numpy.random numpy.typing scipy scipy.fft scipy.interpolate scipy.linalg
    scipy.ndimage scipy.signal scipy.signal.windows scipy.sparse scipy.sparse.linalg
    scipy.spatial scipy.spatial.distance scipy.special scipy.stats
""".split())
_ESTIMATORS = {
    "sklearn.cluster": {"KMeans", "MiniBatchKMeans", "kmeans_plusplus"},
    "sklearn.decomposition": {"PCA", "IncrementalPCA", "TruncatedSVD"},
    "sklearn.discriminant_analysis": {"LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis"},
    "sklearn.isotonic": {"IsotonicRegression", "isotonic_regression"},
    "sklearn.mixture": {"GaussianMixture"},
    "sklearn.model_selection": {"GroupKFold"},
}
_TORCH = {"torch", "torch.fft", "torch.linalg"}
_TORCH_MATH = frozenset("""
    inference_mode is_grad_enabled is_inference_mode_enabled Tensor tensor
    from_numpy as_tensor float32 float64 double float int32 int64 bool device
    empty zeros ones eye arange diag stack cat transpose matmul mm bmm einsum
    cholesky_solve cholesky_inverse sum mean sqrt square abs fft linalg
""".split())
_FIELDS = frozenset("""
    patient_id patientid patient_ids ecg_id record_id record_number filename
    filename_hr filename_lr report age sex gender scp_codes
    strat_fold ptbxl_strat_fold validated_by device_id recording_date
    teacher teacher_logits teacher_probs teacher_probabilities distillation
    pretrained pretrained_weights external_data metadata
""".split())
_KEYPOINTS = {"qrs_on", "qrs_off", "t_off"}
_UNSAFE = frozenset("""
    __import__ __builtins__ __file__ open input eval exec compile globals locals
    vars getattr setattr delattr breakpoint help dir memoryview
    os sys io pathlib subprocess socket importlib builtins ctypes ctypeslib
    pickle marshal load loads loadtxt genfromtxt fromfile tofile memmap
    open_memmap savez savez_compressed save savetxt dump dumps DataSource
    read_text read_bytes write_text write_bytes read_csv read_hdf
    autograd backward requires_grad_ enable_grad set_grad_enabled optim nn
    optimize minimize minimize_scalar fmin_l_bfgs_b least_squares curve_fit
    get_type_hints read_table read_excel read_pickle read_parquet
""".split())
_MODEL = re.compile(
    r"^(?:(?:multi|mini)?rocket(?:classifier|transform)?|elm|cnn|mlp|ssm|"
    r"resnet\d*|transformer|adamw?|sgd|lbfgs|gbdt|xgboost|lightgbm|catboost|"
    r"(?:sparse|gaussian)?randomprojection|(?:hist)?gradientboosting|xgb|lgbm|"
    r"neuralnetwork|extremelearningmachine|conv[123]d|gradientdescent)"
    r"(?:classifier|regressor|layer|model)?$", re.I,
)


def _forbidden(name: str) -> bool:
    return (name in _UNSAFE or name.lower() in _FIELDS
            or bool(_MODEL.fullmatch(name.replace("_", ""))))


def _import_error(module: str, names=(), level: int = 0) -> str | None:
    if level:
        if level != 1 or module != "inference":
            return "only the local .inference module is allowed"
    elif module not in _MODULES and module not in _ESTIMATORS and module not in _TORCH:
        return f"unapproved import {module!r}"
    for name in names or ():
        if name == "*" or name.startswith("_") or _forbidden(name):
            return f"forbidden import {module}.{name}"
        if module in _ESTIMATORS and name not in _ESTIMATORS[module]:
            return f"unapproved estimator {module}.{name}"
        if module == "torch" and name not in _TORCH_MATH:
            return f"unapproved tensor operation torch.{name}"
        if module == "scipy" and f"scipy.{name}" not in _MODULES:
            return f"unapproved import scipy.{name}"
    return None


def audit_source(source: str | bytes, filename: str) -> None:
    """Check one source snapshot, including unreachable branches and aliases."""
    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError, UnicodeError) as exc:
        raise PolicyViolation(f"{filename}: invalid Python source: {exc}") from exc
    inference = Path(filename).name == "inference.py"
    torch_names = {"torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            torch_names.update(a.asname or "torch" for a in node.names if a.name == "torch")

    for node in ast.walk(tree):
        def reject(reason: str) -> None:
            raise PolicyViolation(f"{filename}:{node.lineno}: {reason}")

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                if isinstance(node, ast.Import):
                    module = item.name
                    reason = _import_error(module)
                    if module in _ESTIMATORS:
                        reject("use explicit from-imports for sklearn estimators")
                else:
                    module = node.module or ""
                    if node.level and Path(filename).name != "training.py":
                        reject("only training.py may import .inference")
                    reason = _import_error(module, [item.name], node.level)
                if reason:
                    reject(reason)
                if inference and (module in _TORCH or module == "numpy.random"
                                  or (module == "numpy" and item.name == "random")):
                    reject("inference must use deterministic CPU math")
        elif isinstance(node, (ast.Name, ast.arg, ast.Attribute, ast.keyword,
                               ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node, ast.Attribute):
                name = node.attr
                private_field = isinstance(node.value, ast.Name) and node.value.id == "self"
                if name.startswith("_") and not (private_field and not name.startswith("__")):
                    reject(f"private attribute {name!r}")
                if name.lower() in _KEYPOINTS:
                    reject(f"external keypoint field {name!r}")
                if isinstance(node.value, ast.Name) and node.value.id in torch_names:
                    if name not in _TORCH_MATH:
                        reject(f"unapproved tensor operation torch.{name}")
                if inference and name in {"random", "rvs"}:
                    reject("inference must be deterministic")
            elif isinstance(node, (ast.arg, ast.keyword)):
                name = node.arg or ""
            elif isinstance(node, ast.Name):
                name = node.id
            else:
                name = node.name
            if _forbidden(name):
                reject(f"forbidden symbol {name!r}")
            if name == "requires_grad":
                reading = isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                disabled = (isinstance(node, ast.keyword) and isinstance(node.value, ast.Constant)
                            and node.value.value is False)
                if not (reading or disabled):
                    reject("requires_grad must be literal False")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            key = node.value.casefold()
            if key in _FIELDS or key in _KEYPOINTS or key == "requires_grad":
                reject(f"forbidden metadata or training key {key!r}")
            if key in {"lbfgs", "l-bfgs-b", "l-bfgs", "sgd", "adam", "adamw"}:
                reject(f"gradient optimizer {key!r}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "inference_mode":
                if node.args or node.keywords:
                    reject("only torch.inference_mode() is allowed")


def audit_source_tree(root: Path) -> None:
    """Audit every Python file recursively. The evaluator fixes the entry points."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise PolicyViolation(f"expected a policy directory: {root}")
    found = False
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise PolicyViolation(f"policy source may not be a symlink: {path}")
        if path.is_file() and path.suffix.lower() == ".py":
            audit_source(path.read_bytes(), str(path))
            found = True
    if not found:
        raise PolicyViolation(f"no policy sources in {root}")


# An audit hook sees pre-bound open/socket aliases too. CPython hooks cannot be
# removed, so register once and keep the hook inert outside guarded contexts.
_violations: ContextVar[list[str] | None] = ContextVar("policy_violations", default=None)
_lock = RLock()
_BLOCKED_EVENTS = (
    "socket.", "subprocess.", "os.", "shutil.", "ctypes.", "winreg.", "mmap.",
    "sqlite3.", "urllib.", "http.", "ftplib.", "pickle.", "webbrowser.",
)


def _deny(reason: str) -> None:
    errors = _violations.get()
    if errors is not None and not errors:
        errors.append(reason)
    raise PolicyViolation(reason)


def _audit_event(event: str, args: tuple) -> None:
    if _violations.get() is None:
        return
    if event in {"open", "builtins.input", "sys.addaudithook", "sys.settrace",
                 "sys.setprofile", "sys._getframe"} or event.startswith(_BLOCKED_EVENTS):
        _deny(f"forbidden runtime event {event}")


@cache
def _prepare_runtime() -> None:
    for name in sorted(_MODULES | _ESTIMATORS.keys()):
        importlib.import_module(name)
    # KMeans and GaussianMixture lazily probe OpenMP and native libraries on
    # first fit. Prepare only those caches, never grant the policy ctypes or
    # system access. Older sklearn releases may lack these optional helpers.
    try:
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
        from sklearn.utils.parallel import _get_threadpool_controller
    except ImportError:
        pass
    else:
        _openmp_effective_n_threads()
        # Resolve the BLAS set_num_threads symbols before ctypes is blocked.
        with _get_threadpool_controller().limit(limits=1, user_api="blas"):
            pass
    sys.addaudithook(_audit_event)


def _guarded_import(original):
    def checked(name, globals=None, locals=None, fromlist=(), level=0):
        if _violations.get() is not None:
            caller = (globals or {}).get("__name__", "")
            # ndarray reductions use PyImport_ImportModule from C, retaining
            # the candidate's globals and passing an empty list as fromlist.
            core_helper = (fromlist == [] and name in sys.modules
                           and name.startswith(("numpy._core.", "numpy.core.")))
            # Trusted mathematical libraries also import their private helpers.
            if not core_helper and caller.partition(".")[0] not in {
                    "numpy", "scipy", "pywt", "sklearn", "torch"}:
                reason = _import_error(name, fromlist, level)
                if reason:
                    _deny(reason)
                if level and (globals or {}).get("__package__") != "_hl_candidate":
                    _deny("relative imports require the audited candidate package")
                if name in _TORCH and "torch" not in sys.modules:
                    _deny("optional torch must be preloaded by the harness")
        return original(name, globals, locals, fromlist, level)
    return checked


def _guard_torch(stack: ExitStack, torch) -> None:
    """If the harness has loaded torch, keep even factory calls gradient-free."""
    stack.enter_context(torch.inference_mode())
    # A pre-bound alias (including a parameterless layer) need not make any
    # tensor calls. Check construction at the common Module base as well.
    init = torch.nn.Module.__init__

    def checked_init(self, *args, **kwargs):
        if _violations.get() is not None:
            _deny("forbidden torch.nn.Module")
        return init(self, *args, **kwargs)

    stack.callback(setattr, torch.nn.Module, "__init__", init)
    torch.nn.Module.__init__ = checked_init

    class MathOnly(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if (not torch.is_inference_mode_enabled() or torch.is_grad_enabled()
                    or (kwargs or {}).get("requires_grad", False)
                    or func.__name__ in {"requires_grad_", "backward"}
                    or (func.__name__ == "__set__" and func.__self__ is torch.Tensor.requires_grad)):
                _deny("tensor operations require inference mode and zero autograd")
            return func(*args, **(kwargs or {}))

    stack.enter_context(MathOnly())


@contextmanager
def runtime_guard() -> Iterator[None]:
    """Protect module execution, training and inference, including cached imports.

    Materialize inputs and compile audited code before entering. Keep filesystem
    operations, metrics and artifact serialization outside. A swallowed violation
    still fails the run. Guarded phases may be nested and run serially.
    """
    with _lock, ExitStack() as stack:
        if _violations.get() is not None:
            yield
            return
        _prepare_runtime()
        if "torch" in sys.modules:
            _guard_torch(stack, sys.modules["torch"])
        original = builtins.__import__
        stack.callback(setattr, builtins, "__import__", original)
        builtins.__import__ = _guarded_import(original)
        errors: list[str] = []
        token = _violations.set(errors)
        stack.callback(_violations.reset, token)
        yield
        if errors:
            raise PolicyViolation(errors[0])
