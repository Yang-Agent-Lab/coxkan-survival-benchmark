from __future__ import annotations

import numpy as np
from sksurv.linear_model import CoxPHSurvivalAnalysis

from .coxkan import _breslow_estimator, _make_step_fn
from .base import BaseModel


class CoxPHModel(BaseModel):
    name = "CoxPH"

    def __init__(self, alpha: float = 0.0):
        self.alpha = alpha
        self.model: CoxPHSurvivalAnalysis | None = None
        self._event_times: np.ndarray | None = None
        self._cum_hazard: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model = CoxPHSurvivalAnalysis(alpha=float(self.alpha))
        self.model.fit(X_train, y_train)
        risk = self.predict_risk(X_train)
        self._event_times, self._cum_hazard = _breslow_estimator(
            risk, y_train["time"], y_train["event"]
        )

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return np.asarray(self.model.predict(X), dtype=float)

    def predict_surv_fn(self, X: np.ndarray) -> list:
        assert self._event_times is not None and self._cum_hazard is not None
        log_risk = self.predict_risk(X)
        fns = []
        for lp in log_risk:
            surv = np.exp(-self._cum_hazard * np.exp(np.clip(lp, -50.0, 50.0)))
            fns.append(_make_step_fn(self._event_times, surv))
        return fns
