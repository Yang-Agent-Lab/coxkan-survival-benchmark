"""
Unified evaluation interface for survival models.

All functions expect:
  y_train, y_test : structured arrays with dtype [('event', bool), ('time', float)]
  surv_fns        : list of step functions (one per test sample), each callable at time t
  risk_scores     : 1-D array of predicted risk (higher = worse prognosis)
"""
from __future__ import annotations
import numpy as np
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    integrated_brier_score,
    brier_score,
)


# ── dtype helpers ──────────────────────────────────────────────────────────

def make_structured(event: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Build sksurv structured array from event/time arrays."""
    dt = np.dtype([("event", bool), ("time", float)])
    y = np.empty(len(event), dtype=dt)
    y["event"] = event.astype(bool)
    y["time"] = time.astype(float)
    return y


# ── individual metrics ─────────────────────────────────────────────────────

def harrell_c(y_test: np.ndarray, risk_scores: np.ndarray) -> float:
    """Harrell's C-index (concordance_index_censored)."""
    c, *_ = concordance_index_censored(y_test["event"], y_test["time"], risk_scores)
    return float(c)


def uno_c(
    y_train: np.ndarray,
    y_test: np.ndarray,
    risk_scores: np.ndarray,
    tau: float | None = None,
) -> float:
    """
    Uno's IPCW C-index (concordance_index_ipcw from scikit-survival).
    tau defaults to 90th percentile of test event times.
    """
    y_test_eval = _truncate_test_to_train_support(y_train, y_test)
    if tau is None:
        event_times = y_test_eval["time"][y_test_eval["event"]]
        if len(event_times) == 0:
            return float("nan")
        tau = float(np.percentile(event_times, 90))
    tau = min(float(tau), _support_upper_bound(y_train))
    result = concordance_index_ipcw(y_train, y_test_eval, risk_scores, tau=tau)
    return float(result[0])


def ibs(
    y_train: np.ndarray,
    y_test: np.ndarray,
    surv_fns: list,
    n_times: int = 100,
) -> float:
    """
    Integrated Brier Score over (t_min, t_max) of test event times.
    surv_fns: list of callables, surv_fns[i](t) → survival probability at time t.
    """
    y_test_eval = _truncate_test_to_train_support(y_train, y_test)
    times = _eval_times(y_test_eval, n_times, upper_bound=_support_upper_bound(y_train))
    surv_matrix = _surv_matrix(surv_fns, times)
    score = integrated_brier_score(y_train, y_test_eval, surv_matrix, times)
    return float(score)


def brier_at_times(
    y_train: np.ndarray,
    y_test: np.ndarray,
    surv_fns: list,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Brier score at specific time points.
    Returns (times, scores).
    """
    y_test_eval = _truncate_test_to_train_support(y_train, y_test)
    upper_bound = _support_upper_bound(y_train)
    times = np.asarray(times, dtype=float)
    times = times[times <= upper_bound]
    if len(times) == 0:
        raise ValueError("No evaluation times remain within training support.")
    surv_matrix = _surv_matrix(surv_fns, times)
    t_out, scores = brier_score(y_train, y_test_eval, surv_matrix, times)
    return np.array(t_out), np.array(scores)


# ── aggregate evaluator ────────────────────────────────────────────────────

def evaluate_all(
    y_train: np.ndarray,
    y_test: np.ndarray,
    risk_scores: np.ndarray,
    surv_fns: list | None = None,
    *, tracker=None, metadata: dict | None = None, step: int | None = None,
) -> dict:
    """
    Compute all primary and secondary metrics.

    Returns dict with keys: harrell_c, uno_c, ibs (if surv_fns provided).
    """
    results = {}
    results["harrell_c"] = harrell_c(y_test, risk_scores)
    results["uno_c"] = uno_c(y_train, y_test, risk_scores)
    if surv_fns is not None:
        results["ibs"] = ibs(y_train, y_test, surv_fns)
    from tracking.swanlab_tracker import log_evaluation
    log_evaluation(results, (y_train, y_test, risk_scores), tracker=tracker, metadata=metadata, step=step)
    return results


# ── internal helpers ───────────────────────────────────────────────────────

def _eval_times(y: np.ndarray, n: int, upper_bound: float | None = None) -> np.ndarray:
    """Linearly spaced times between 5th and 95th percentile of event times."""
    event_times = y["time"][y["event"]]
    if len(event_times) == 0:
        raise ValueError("No event times available for evaluation.")
    t_min = float(np.percentile(event_times, 5))
    t_max = float(np.percentile(event_times, 95))
    if upper_bound is not None:
        t_max = min(t_max, float(upper_bound))
    if t_max <= t_min:
        t_max = np.nextafter(t_min, np.inf)
    return np.linspace(t_min, t_max, n)


def _support_upper_bound(y_train: np.ndarray) -> float:
    """
    IPCW-based metrics require evaluation strictly below the largest observed
    training time. Use the closest representable float below that boundary.
    """
    train_max = float(np.max(y_train["time"]))
    return float(np.nextafter(train_max, -np.inf))


def _truncate_test_to_train_support(
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> np.ndarray:
    """
    Restrict test follow-up to the training support used by IPCW metrics.

    Samples whose observed time exceeds the training maximum are administratively
    censored at the training boundary instead of causing the whole evaluation to
    fail. This preserves the experiment design while keeping metrics identifiable.
    """
    cutoff = _support_upper_bound(y_train)
    y_eval = y_test.copy()
    overflow = y_eval["time"] > cutoff
    if np.any(overflow):
        y_eval["time"][overflow] = cutoff
        y_eval["event"][overflow] = False
    return y_eval


def _surv_matrix(surv_fns: list, times: np.ndarray) -> np.ndarray:
    """
    Build (n_samples, n_times) survival probability matrix.
    surv_fns[i] is callable: t -> float.
    """
    n = len(surv_fns)
    m = len(times)
    mat = np.empty((n, m))
    for i, fn in enumerate(surv_fns):
        for j, t in enumerate(times):
            mat[i, j] = float(fn(t))
    return mat
