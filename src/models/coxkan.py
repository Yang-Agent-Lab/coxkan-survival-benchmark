"""
CoxKAN wrapper.

This file restores the local wrapper layer around the external `coxkan` package
while preserving the project's `BaseModel` interface:

- fit(X_train, y_train)
- predict_risk(X)
- predict_surv_fn(X)

The paper role is unchanged: this is still the project's interpretable
nonlinear PH model, not a different method.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
import sys
import threading
import warnings
import numpy as np
import pandas as pd
import torch

# Guard against the project root (which contains a coxkan.py shim) shadowing the
# installed `coxkan` package. Temporarily remove paths that include this models/
# directory or its parent from sys.path before importing the external package.
_project_root = str(Path(__file__).resolve().parents[1])
_removed_paths = [p for p in sys.path if p == _project_root]
for _p in _removed_paths:
    sys.path.remove(_p)
from coxkan import CoxKAN
for _p in _removed_paths:
    sys.path.insert(0, _p)

from .base import BaseModel


# ---------------------------------------------------------------------------
# Device-correctness patches for the vendored pykan / coxkan stack.
#
# Upstream `kan` hardcodes device='cpu' defaults deep inside the spline helpers
# and `KAN.__init__` never propagates `device` down to the KANLayers, so a model
# whose parameters live on CUDA hits device-mismatch errors in three places:
#   1. spline.B_batch / curve2coef force tensors to a hardcoded 'cpu' default;
#   2. CoxKAN.predict builds a CPU input tensor and never moves it;
#   3. CoxKAN.cindex calls `.numpy()` without `.cpu()`.
# The patches below make these helpers infer the device from their input
# tensors / parameters instead of a hardcoded default. On CPU they are exact
# no-ops (the inferred device equals the original 'cpu' default and `.cpu()` on
# a CPU tensor is a no-op), so the formal CPU results in rescue_safe are
# unaffected; the new behaviour only activates when tensors live on CUDA.
# ---------------------------------------------------------------------------
def _install_pykan_device_patches() -> None:
    import sys

    # NOTE: `kan/__init__.py` rebinds the names `kan.KAN` / `kan.KANLayer` to the
    # *classes*, shadowing the submodules of the same name. `import kan.KANLayer`
    # therefore yields the class, not the module, so we must fetch the real
    # module objects from sys.modules to rebind their module-level globals (the
    # `curve2coef` that the method bodies actually resolve).
    _spline = sys.modules["kan.spline"]
    if getattr(_spline, "_coxkan_device_patched", False):
        return
    _mods = [_spline]
    for _name in ("kan.KANLayer", "kan.KAN"):
        _m = sys.modules.get(_name)
        if _m is not None:
            _mods.append(_m)

    _orig_B_batch = _spline.B_batch
    _orig_curve2coef = _spline.curve2coef

    def B_batch(x, grid, k=0, extend=True, device="cpu"):
        # Infer the device from the eval points instead of the 'cpu' default.
        return _orig_B_batch(x, grid, k=k, extend=extend, device=x.device)

    def curve2coef(x_eval, y_eval, grid, k, device="cpu"):
        # The lstsq is still solved on CPU upstream; only the returned coef's
        # device matters, and it must match the (possibly CUDA) grid/param.
        return _orig_curve2coef(x_eval, y_eval, grid, k, device=grid.device)

    # coef2curve resolves B_batch from spline's own globals, so patching it
    # there covers every coef2curve call site (incl. KANLayer.forward).
    _spline.B_batch = B_batch
    # curve2coef is pulled into KANLayer/KAN via `from .spline import *`, so each
    # module namespace that defines it needs its own rebind.
    for _mod in _mods:
        if hasattr(_mod, "curve2coef"):
            _mod.curve2coef = curve2coef
    _spline._coxkan_device_patched = True


def _patch_coxkan_io() -> None:
    if getattr(CoxKAN, "_coxkan_device_io_patched", False):
        return
    from lifelines.utils import concordance_index

    def predict(self, df):
        assert (
            hasattr(self, "duration_col")
            and hasattr(self, "event_col")
            and hasattr(self, "covariates")
        ), "Dataset metadata not registered. Please train model or use process_data."
        dev = next(self.parameters()).device
        X = torch.tensor(df[self.covariates].values, dtype=torch.float32).to(dev)
        return pd.Series(self(X).cpu().detach().numpy().flatten(), index=df.index)

    def cindex(self, df, duration_col=None, event_col=None):
        if duration_col is None and event_col is None:
            assert hasattr(self, "duration_col") and hasattr(self, "event_col"), (
                "Dataset metadata not registered. Please train model or use process_data."
            )
            duration_col, event_col = self.duration_col, self.event_col
        dev = next(self.parameters()).device
        X = torch.tensor(
            df.drop([self.duration_col, self.event_col], axis=1).values,
            dtype=torch.float32,
        ).to(dev)
        log_ph = self(X).cpu().detach().numpy().flatten()
        return concordance_index(df[duration_col], -log_ph, df[event_col])

    CoxKAN.predict = predict
    CoxKAN.cindex = cindex
    CoxKAN._coxkan_device_io_patched = True


_install_pykan_device_patches()
_patch_coxkan_io()


_LOGGER_HOOK_LOCK = threading.Lock()


@contextmanager
def _observe_upstream_logger(use_outer_val):
    """Observe existing Logger append calls without computing new metrics.

    Only the owning thread and active tracker receive observations. Other
    threads receive the original Logger even while the factory is installed.
    """
    from tracking.swanlab_tracker import current_tracker, log_metrics
    from coxkan.utils import Logger as original_logger
    tracker = current_tracker()
    globals_ = CoxKAN.train.__globals__
    if tracker is None or tracker.mode == 'disabled':
        yield False
        return
    if not _LOGGER_HOOK_LOCK.acquire(blocking=False):
        yield False
        return
    owner = (os.getpid(), threading.get_ident())
    try:
        if globals_.get('Logger') is not original_logger:
            yield False
            return

        class ObservedList(list):
            def __init__(self, values, logger):
                super().__init__(values)
                self.logger = logger

            def append(self, value):
                super().append(value)
                if (os.getpid(), threading.get_ident()) != owner or current_tracker() is not tracker:
                    return
                try:
                    data = self.logger.data
                    reference = 'validation' if use_outer_val else 'train_reference'
                    metrics = {'train/sqrt_cox_loss': float(data['train_loss'][-1]),
                               'train/harrell_c': float(data['train_cindex'][-1]),
                               reference + '/sqrt_cox_loss': float(data['val_loss'][-1]),
                               reference + '/harrell_c': float(value)}
                    log_metrics(metrics, step=len(self))
                except Exception as exc:
                    # A tracking failure must never change training state.
                    try: warnings.warn('CoxKAN tracking observation failed: ' + type(exc).__name__, RuntimeWarning)
                    except Exception: pass

        observed_loggers = []

        class ObservedData(dict):
            def __init__(self, logger):
                super().__init__(logger.data)
                self.logger = logger

            def __setitem__(self, key, value):
                if key == 'val_cindex' and type(value) is list:
                    value = ObservedList(value, self.logger)
                super().__setitem__(key, value)

        def factory(*args, **kwargs):
            logger = original_logger(*args, **kwargs)
            if (os.getpid(), threading.get_ident()) == owner and current_tracker() is tracker:
                logger.data = ObservedData(logger)
                observed_loggers.append(logger)
            return logger

        globals_['Logger'] = factory
        try:
            yield True
        finally:
            for logger in observed_loggers:
                data = dict(logger.data)
                if isinstance(data.get('val_cindex'), ObservedList):
                    data['val_cindex'] = list(data['val_cindex'])
                logger.data = data
            if globals_.get('Logger') is factory:
                globals_['Logger'] = original_logger
            else:
                warnings.warn('CoxKAN Logger changed by another hook; preserving that hook', RuntimeWarning)
    finally:
        _LOGGER_HOOK_LOCK.release()


def _resolve_device(requested: str) -> str:
    """Resolve the effective device. CK_DEVICE env var overrides the argument.

    CK_GPU_FRAC (float 0–1): if set and device is not 'cpu', calls
    torch.cuda.set_per_process_memory_fraction() to cap this process's
    VRAM usage. Useful when sharing a GPU with other tenants (e.g. vLLM).
    Example: CK_GPU_FRAC=0.05 limits each worker to ~1.2 GB on a 24 GB card.
    """
    dev = str(os.environ.get("CK_DEVICE", requested) or "cpu").strip()
    if dev != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CoxKANModel requested device={dev!r} but torch.cuda.is_available() is False"
        )
    if dev != "cpu":
        frac_str = os.environ.get("CK_GPU_FRAC", "")
        if frac_str:
            try:
                frac = float(frac_str)
                if 0 < frac <= 1:
                    torch.cuda.set_per_process_memory_fraction(frac, device=0)
            except (ValueError, RuntimeError):
                pass  # already set or invalid — ignore silently
    return dev


def _force_module_device(model: CoxKAN, device: str) -> None:
    """Move every parameter/buffer plus the stray plain-attribute tensors that
    pykan keeps outside the module registry (`self.device`, `weight_sharing`,
    `lock_id`) onto ``device``. Without this the KANLayer.forward
    ``.to(self.device)`` calls and ``self.grid[self.weight_sharing]`` indexing
    would land on the wrong device even after ``model.to(device)``."""
    model.to(device)
    model.device = device
    for m in model.modules():
        # KANLayers carry a `.device` string and cpu-built index tensors.
        if hasattr(m, "weight_sharing"):
            m.device = device
            m.weight_sharing = m.weight_sharing.to(device)
            if hasattr(m, "lock_id"):
                m.lock_id = m.lock_id.to(device)


def _make_step_fn(times: np.ndarray, values: np.ndarray):
    """Return a callable survival function with linear interpolation."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    values = np.clip(values, 0.0, 1.0)
    values = np.minimum.accumulate(values)

    def fn(t: float) -> float:
        if t <= times[0]:
            # Survival before the first observed event should stay at 1.
            return 1.0
        if t >= times[-1]:
            return float(values[-1])
        return float(np.interp(t, times, values))

    return fn


def _breslow_estimator(
    log_risk: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Breslow baseline cumulative hazard estimator.

    Parameters
    ----------
    log_risk:
        Log partial hazard for each training sample.
    times:
        Observed follow-up time.
    events:
        Event indicator.
    """
    log_risk = np.asarray(log_risk, dtype=float).reshape(-1)
    times = np.asarray(times, dtype=float).reshape(-1)
    events = np.asarray(events, dtype=bool).reshape(-1)

    order = np.argsort(times)
    times = times[order]
    events = events[order]
    hazard_ratio = np.exp(np.clip(log_risk[order], -50.0, 50.0))

    event_times = np.unique(times[events])
    if len(event_times) == 0:
        # Degenerate fallback. The caller still expects a usable function.
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])

    cum_hazard = []
    running = 0.0
    for t in event_times:
        d_t = float(np.sum((times == t) & events))
        risk_set = float(np.sum(hazard_ratio[times >= t]))
        running += d_t / max(risk_set, 1e-12)
        cum_hazard.append(running)

    return event_times.astype(float), np.asarray(cum_hazard, dtype=float)


@contextmanager
def _clip_adam_gradients(max_norm: float | None):
    """Temporarily clip gradients inside torch Adam.step without touching global training code."""
    if max_norm is None:
        yield
        return

    original_step = torch.optim.Adam.step

    def clipped_step(optimizer, closure=None):
        params = []
        for group in optimizer.param_groups:
            params.extend([p for p in group["params"] if p.grad is not None])
        if params:
            torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        return original_step(optimizer, closure)

    torch.optim.Adam.step = clipped_step
    try:
        yield
    finally:
        torch.optim.Adam.step = original_step


@contextmanager
def _legacy_torch_load():
    """
    Force legacy torch.load behavior for third-party CoxKAN checkpoints.

    PyTorch 2.6+ defaults weights_only=True, but upstream coxkan saves extra
    pandas objects into its temporary checkpoint and then reloads them during
    training. These checkpoints are created locally by the current process, so
    we can safely restore the old behavior in this narrow scope.
    """
    original_load = torch.load

    def compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = compat_load
    try:
        yield
    finally:
        torch.load = original_load


class CoxKANModel(BaseModel):
    name = "CoxKAN"

    def __init__(
        self,
        width_hidden: list | None = None,
        grid: int = 5,
        k: int = 3,
        steps: int = 100,
        lr: float = 0.01,
        seed: int = 42,
        grad_clip: float | None = None,
        early_stopping: bool = False,
        lamb: float = 0.0,
        device: str = "cpu",
        optimizer: str = "Adam",
    ):
        self._device = _resolve_device(device)
        # Optimizer passed straight through to pykan's KAN.train(opt=...). The
        # DEFAULT IS "Adam" so the formal baseline / gate training dynamics are
        # bit-for-bit unchanged; "LBFGS" is an opt-in speed experiment that must
        # be head-to-head validated before adoption (it changes training
        # dynamics and could shift learned shape amplitudes / gate decisions).
        optimizer = str(optimizer)
        if optimizer not in ("Adam", "LBFGS"):
            raise ValueError(f"CoxKANModel optimizer must be 'Adam' or 'LBFGS', got {optimizer!r}")
        self._optimizer = optimizer
        self._width_hidden = width_hidden or []
        self._grid = grid
        self._k = k
        self._steps = steps
        self._lr = lr
        self._seed = seed
        self._grad_clip = grad_clip
        self._early_stopping = early_stopping
        self._lamb = float(lamb)  # L1/entropy sparsity strength (suppresses null-feature shapes)

        self._model: CoxKAN | None = None
        self._feature_names: list[str] | None = None
        self._breslow_times: np.ndarray | None = None
        self._breslow_H0: np.ndarray | None = None
        self._train_log: dict | None = None
        self._fit_meta: dict | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> None:
        n_features = X_train.shape[1]
        self._feature_names = [f"X{i+1}" for i in range(n_features)]

        df_train_raw = self._to_dataframe(X_train, y_train)
        use_outer_val = X_val is not None and y_val is not None
        df_ref_raw = self._to_dataframe(X_val, y_val) if use_outer_val else df_train_raw.copy()
        width = [n_features, *self._width_hidden, 1]

        # Pass device at construction so the KAN base initialises parameters on
        # the target device; the train loop moves data with .to(device), so model
        # and data must agree (coxkan 0.0.2 does not move the model itself).
        self._model = CoxKAN(
            width=width,
            grid=self._grid,
            k=self._k,
            seed=self._seed,
            device=self._device,
        )

        # When outer validation is available, pass it through as the reference set
        # so early stopping actually respects the experiment-level split.
        df_train_proc, df_ref_proc = self._model.process_data(
            df_train_raw.copy(),
            df_ref_raw.copy(),
            duration_col="time",
            event_col="event",
            covariates=self._feature_names,
            categorical_covariates=False,
            normalization="standard",
        )
        # Move the freshly-constructed (CPU, seeded) model onto the target
        # device. Construction stays on CPU so the seeded init is bit-identical
        # to the formal CPU path; only the forward/backward compute moves.
        if self._device != "cpu":
            _force_module_device(self._model, self._device)

        use_early_stopping = bool(self._early_stopping and use_outer_val)
        # NOTE: _clip_adam_gradients only patches torch.optim.Adam.step, so for
        # opt="LBFGS" grad_clip is inert (LBFGS uses a strong-Wolfe line search
        # that self-limits step size). This is recorded in fit_metadata.
        with _clip_adam_gradients(self._grad_clip), _legacy_torch_load(), _observe_upstream_logger(use_outer_val) as live_observed:
            self._train_log = self._model.train(
                df_train_proc,
                df_ref_proc,
                duration_col="time",
                event_col="event",
                covariates=self._feature_names,
                opt=self._optimizer,
                lr=self._lr,
                steps=self._steps,
                lamb=self._lamb,
                early_stopping=use_early_stopping,
                # The upstream package assumes log >= 1 and does modulo on it.
                log=max(int(self._steps) + 1, 1),
                progress_bar=False,
                device=self._device,
            )
        # Fallback uses the upstream Logger data only after train has returned.
        from tracking.swanlab_tracker import current_tracker, log_metrics
        log_data = getattr(self._train_log, 'data', self._train_log)
        if not live_observed and current_tracker() is not None and isinstance(log_data, dict):
            ref_name = "validation" if use_outer_val else "train_reference"
            fields = {"train_loss": "post_fit/train/sqrt_cox_loss",
                      "train_cindex": "post_fit/train/harrell_c",
                      "val_loss": "post_fit/" + ref_name + "/sqrt_cox_loss",
                      "val_cindex": "post_fit/" + ref_name + "/harrell_c"}
            for source, key in fields.items():
                for index, value in enumerate(log_data.get(source, []), 1):
                    log_metrics({key: float(value)}, step=index)
        self._fit_meta = {
            "tracking_observation": "live" if live_observed else "post_fit",
            "used_outer_val_ref": bool(use_outer_val),
            "early_stopping_requested": bool(self._early_stopping),
            "early_stopping_effective": bool(use_early_stopping),
            "configured_steps": int(self._steps),
            "best_step": self._extract_best_step(self._train_log),
            "optimizer": self._optimizer,
            "grad_clip_effective": bool(self._grad_clip is not None and self._optimizer == "Adam"),
        }

        # Release PyTorch's VRAM allocator cache after each training run so
        # co-tenant processes (e.g. vLLM) can reclaim unused GPU memory.
        if self._device != "cpu":
            torch.cuda.empty_cache()

        train_log_risk = self._model.predict(df_train_proc).values.astype(float)
        self._validate_risk_scores(train_log_risk, stage="fit/train")
        self._breslow_times, self._breslow_H0 = _breslow_estimator(
            train_log_risk,
            y_train["time"].astype(float),
            y_train["event"].astype(bool),
        )

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None
        df = self._transform_features(X)
        risk = self._model.predict(df).values.astype(float)
        self._validate_risk_scores(risk, stage="predict")
        return risk

    def predict_surv_fn(self, X: np.ndarray) -> list:
        assert self._model is not None
        assert self._breslow_times is not None and self._breslow_H0 is not None

        log_risk = self.predict_risk(X)
        fns = []
        for lp in log_risk:
            h = np.exp(np.clip(lp, -50.0, 50.0))
            surv = np.exp(-self._breslow_H0 * h)
            self._validate_survival_curve(surv)
            fns.append(_make_step_fn(self._breslow_times, surv))
        return fns

    @property
    def fit_metadata(self) -> dict:
        return dict(self._fit_meta or {})

    def _to_dataframe(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
    ) -> pd.DataFrame:
        assert self._feature_names is not None
        df = pd.DataFrame(np.asarray(X, dtype=float), columns=self._feature_names)
        if y is not None:
            df["time"] = y["time"].astype(float)
            df["event"] = y["event"].astype(int)
        return df

    def _transform_features(self, X: np.ndarray) -> pd.DataFrame:
        """
        Apply the training-time normalizer recorded by the external CoxKAN model.
        """
        assert self._model is not None
        df = self._to_dataframe(X)
        if hasattr(self._model, "normalizer") and self._model.normalizer is not None:
            mean_like, scale_like = self._model.normalizer
            df[self._feature_names] = (
                df[self._feature_names] - mean_like[self._feature_names]
            ) / scale_like[self._feature_names]
        return df

    @staticmethod
    def _validate_risk_scores(risk: np.ndarray, stage: str) -> None:
        risk = np.asarray(risk, dtype=float)
        if not np.all(np.isfinite(risk)):
            raise ValueError(f"CoxKAN risk scores contain NaN/inf at stage={stage}")

    @staticmethod
    def _validate_survival_curve(surv: np.ndarray) -> None:
        surv = np.asarray(surv, dtype=float)
        if not np.all(np.isfinite(surv)):
            raise ValueError("CoxKAN survival curve contains NaN/inf")
        if np.any(surv < -1e-8) or np.any(surv > 1.0 + 1e-8):
            raise ValueError("CoxKAN survival curve falls outside [0, 1]")
        if np.any(np.diff(surv) > 1e-8):
            raise ValueError("CoxKAN survival curve is not monotone non-increasing")

    @staticmethod
    def _extract_best_step(train_log) -> int | None:
        # CoxKAN.train() returns a Logger object, not a plain dict.
        data = train_log.data if hasattr(train_log, "data") else train_log
        if not isinstance(data, dict):
            return None
        for key in ("best_step", "best_iter", "stop_step", "stopped_step", "best_epoch"):
            value = data.get(key)
            if isinstance(value, (int, np.integer)):
                return int(value)
        # Infer from val_cindex: upstream saves the best model at argmax(val_cindex),
        # but never records which step that was. Reconstruct it here.
        val_cindex = data.get("val_cindex")
        if val_cindex and len(val_cindex) > 0:
            return int(np.argmax(val_cindex))
        return None
