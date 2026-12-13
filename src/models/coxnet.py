from __future__ import annotations

import numpy as np
from sksurv.linear_model import CoxnetSurvivalAnalysis

from .coxkan import _breslow_estimator, _make_step_fn
from .base import BaseModel


class CoxNetModel(BaseModel):
    name = "CoxNet"

    def __init__(self, l1_ratio: float = 0.5, n_alphas: int = 20, val_size: float = 0.0,
                 alpha_min_ratio: float = 0.01, max_iter: int = 100000):
        self.l1_ratio = l1_ratio
        self.n_alphas = n_alphas
        self.val_size = val_size
        self.alpha_min_ratio = alpha_min_ratio
        self.max_iter = max_iter
        self.model: CoxnetSurvivalAnalysis | None = None
        self.best_alpha_: float | None = None
        self._event_times: np.ndarray | None = None
        self._cum_hazard: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> None:
        # On high-dim data the elastic-net path can diverge at small alphas
        # (sksurv raises ArithmeticError "weights are too large"). Bound the path
        # with alpha_min_ratio and retry with progressively larger values.
        model = None
        for amr in (float(self.alpha_min_ratio), 0.05, 0.1, 0.3, 0.5):
            try:
                cand = CoxnetSurvivalAnalysis(
                    l1_ratio=float(self.l1_ratio), n_alphas=int(self.n_alphas),
                    alpha_min_ratio=amr, max_iter=int(self.max_iter))
                cand.fit(X_train, y_train)
                model = cand
                break
            except ArithmeticError:
                continue
        if model is None:
            # Last resort: heavy ridge-like penalty, very stable
            model = CoxnetSurvivalAnalysis(
                l1_ratio=0.01, n_alphas=int(self.n_alphas),
                alpha_min_ratio=0.5, max_iter=int(self.max_iter))
            model.fit(X_train, y_train)
        best_alpha = None
        best_score = -np.inf
        for alpha in np.asarray(model.alphas_, dtype=float):
            risk = np.asarray(model.predict(X_val, alpha=float(alpha)), dtype=float)
            from sksurv.metrics import concordance_index_censored
            score = float(concordance_index_censored(y_val["event"], y_val["time"], risk)[0])
            if score > best_score:
                best_score = score
                best_alpha = float(alpha)
        self.model = model
        self.best_alpha_ = best_alpha if best_alpha is not None else float(model.alphas_[0])
        risk_train = self.predict_risk(X_train)
        self._event_times, self._cum_hazard = _breslow_estimator(
            risk_train, y_train["time"], y_train["event"]
        )

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return np.asarray(self.model.predict(X, alpha=self.best_alpha_), dtype=float)

    def predict_surv_fn(self, X: np.ndarray) -> list:
        assert self._event_times is not None and self._cum_hazard is not None
        log_risk = self.predict_risk(X)
        return [
            _make_step_fn(self._event_times, np.exp(-self._cum_hazard * np.exp(np.clip(lp, -50.0, 50.0))))
            for lp in log_risk
        ]
